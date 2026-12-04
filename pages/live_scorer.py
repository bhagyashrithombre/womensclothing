from io import BytesIO
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.header("Batch CSV Upload, Validation & Recommendation Prediction")
st.caption(
    "Upload a CSV file, inspect validation diagnostics and summary visuals, repair missing/invalid values, and generate predictions."
)

REQUIRED_FEATURES = ["age", "rating", "positive_feedback_count", "department_name"]
ENGINEERED_COLS = [
    "age",
    "rating",
    "positive_feedback_count",
    "department_name",
    "high_rating",
    "log_feedback",
    "rating_x_age",
]
MODEL_CANDIDATES = [
    Path("models/best_recommended_rf_pipeline.joblib"),
    Path("best_recommended_rf_pipeline.joblib"),
]


@st.cache_resource
def load_inference_pipeline():
    for path in MODEL_CANDIDATES:
        if path.exists():
            return joblib.load(path), str(path)
    return None, None


@st.cache_data(show_spinner="Reading and validating CSV...")
def read_uploaded_csv(file_bytes: bytes) -> tuple[pd.DataFrame | None, str | None]:
    if not file_bytes or len(file_bytes) == 0:
        return None, "The uploaded CSV file is empty (0 bytes)."

    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(BytesIO(file_bytes), encoding=encoding)
            if df.empty or len(df.columns) == 0:
                return None, "The CSV file contains headers but zero data rows."
            df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
            return df, None
        except Exception:
            continue
    return None, "Unable to parse file as a valid CSV (check delimiter and UTF-8/Latin-1 encoding)."


def validate_and_clean_batch(
    raw_df: pd.DataFrame,
    imputation_strategy: str,
    clamp_outliers: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    audit_rows: list[dict] = []

    present_cols = set(raw_df.columns)
    missing_req = [c for c in REQUIRED_FEATURES if c not in present_cols]
    if missing_req:
        warnings.append(
            f"Missing columns {missing_req} were auto-populated with safe defaults so inference can proceed."
        )

    df_work = raw_df.copy()

    default_values = {
        "age": 35.0,
        "rating": 4.0,
        "positive_feedback_count": 0.0,
        "department_name": "Dresses",
    }
    for col, fallback_val in default_values.items():
        if col not in df_work.columns:
            df_work[col] = fallback_val

    num_specs = {
        "age": (18.0, 100.0, 35.0),
        "rating": (1.0, 5.0, 4.0),
        "positive_feedback_count": (0.0, 10000.0, 0.0),
    }

    for col, (low_b, high_b, domain_def) in num_specs.items():
        raw_series = df_work[col]
        orig_nulls = int(raw_series.isna().sum())
        coerced = pd.to_numeric(raw_series, errors="coerce")
        bad_types = int(coerced.isna().sum() - orig_nulls)

        out_of_range = 0
        if clamp_outliers:
            valid_mask = coerced.notna()
            out_of_range = int(((coerced < low_b) | (coerced > high_b)).sum())
            coerced = coerced.clip(lower=low_b, upper=high_b)

        df_work[col] = coerced
        audit_rows.append(
            {
                "Column": col,
                "Original Nulls": orig_nulls,
                "Invalid Non-Numeric": bad_types,
                "Out-of-Range Clamped": out_of_range,
            }
        )

    dept_nulls = int(df_work["department_name"].isna().sum())
    df_work["department_name"] = (
        df_work["department_name"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
    )
    audit_rows.append(
        {
            "Column": "department_name",
            "Original Nulls": dept_nulls,
            "Invalid Non-Numeric": 0,
            "Out-of-Range Clamped": 0,
        }
    )

    if imputation_strategy == "Drop rows with missing values":
        before_n = len(df_work)
        df_work = df_work.dropna(subset=["age", "rating", "positive_feedback_count"]).reset_index(drop=True)
        dropped_n = before_n - len(df_work)
        if dropped_n > 0:
            warnings.append(f"Dropped {dropped_n:,} row(s) containing missing numeric values.")
        if df_work.empty:
            errors.append("All rows were dropped because every row had at least one missing numeric value.")
            return df_work, pd.DataFrame(audit_rows), errors, warnings
    else:
        for col, (_, _, domain_def) in num_specs.items():
            if df_work[col].isna().any():
                if imputation_strategy == "Median imputation" and df_work[col].notna().any():
                    fill_v = float(df_work[col].median())
                elif imputation_strategy == "Mean imputation" and df_work[col].notna().any():
                    fill_v = float(df_work[col].mean())
                else:
                    fill_v = domain_def
                df_work[col] = df_work[col].fillna(fill_v)

    df_work["age"] = df_work["age"].round().astype(int)
    df_work["rating"] = df_work["rating"].round().astype(int)
    df_work["positive_feedback_count"] = df_work["positive_feedback_count"].round().astype(int)

    df_work["high_rating"] = (df_work["rating"] >= 4).astype(int)
    df_work["log_feedback"] = np.log1p(df_work["positive_feedback_count"].clip(lower=0))
    df_work["rating_x_age"] = df_work["rating"] * df_work["age"]

    return df_work, pd.DataFrame(audit_rows), errors, warnings


def generate_sample_template() -> bytes:
    sample = pd.DataFrame(
        {
            "clothing_id": [101, 205, 309, 412, 518],
            "age": [34, 47, None, 29, 61],
            "title": ["Flattering fit", "Runs small", "Great staple", "Disappointed", "Love it"],
            "review_text": [
                "Fits true to size with soft fabric.",
                "Tight in the shoulders, had to return.",
                "Comfortable everyday top.",
                "Material feels thin and cheap.",
                "Gorgeous drape and color.",
            ],
            "rating": [5, 2, 4, 1, 5],
            "positive_feedback_count": [4, 1, None, 0, 7],
            "department_name": ["Dresses", "Tops", "Bottoms", "Jackets", "Dresses"],
        }
    )
    return sample.to_csv(index=False).encode("utf-8")


pipe, loaded_model_str = load_inference_pipeline()
if loaded_model_str:
    st.success(f"Connected to saved pipeline: `{loaded_model_str}`")
else:
    st.info("Using built-in probability fallback (save `models/best_recommended_rf_pipeline.joblib` for model inference).")

# --- Step 1: CSV Upload & Template Download ---
up_col, tpl_col = st.columns([2.4, 0.9])
with up_col:
    uploaded_csv = st.file_uploader(
        "Upload a CSV file for batch recommendation prediction",
        type=["csv"],
        help="Expected columns: age, rating, positive_feedback_count, department_name (optional: review_text, title, clothing_id).",
    )
with tpl_col:
    st.write("")
    st.download_button(
        label="Download Sample CSV Template",
        data=generate_sample_template(),
        file_name="sample_batch_reviews.csv",
        mime="text/csv",
        width="stretch",
    )

if uploaded_csv is None:
    st.info("Upload a `.csv` file above—or download and re-upload the sample CSV template—to validate data, inspect charts, and generate predictions.")
    st.stop()

raw_df, parse_error = read_uploaded_csv(uploaded_csv.getvalue())
if parse_error is not None or raw_df is None:
    st.error(f"File Validation Failed: {parse_error}")
    st.stop()

with st.container(border=True):
    st.subheader("1. Data Validation & Cleaning Options")
    opt1, opt2, opt3 = st.columns([1.2, 1.0, 1.0])
    with opt1:
        impute_mode = st.selectbox(
            "Missing / Invalid Value Strategy",
            options=[
                "Median imputation",
                "Mean imputation",
                "Domain defaults (age=35, rating=4, fb=0)",
                "Drop rows with missing values",
            ],
        )
    with opt2:
        clamp_flag = st.checkbox("Clamp out-of-range values (e.g., rating 1–5, age 18–100)", value=True)
    with opt3:
        decision_thresh = st.slider("Prediction Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

cleaned_df, audit_df, val_errors, val_warnings = validate_and_clean_batch(raw_df, impute_mode, clamp_flag)

for err in val_errors:
    st.error(err)
if val_errors:
    st.stop()

for warn in val_warnings:
    st.warning(warn)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Uploaded Rows", f"{len(raw_df):,}")
k2.metric("Valid Rows Ready", f"{len(cleaned_df):,}")
k3.metric("Total Repaired Cells", f"{int(audit_df[['Original Nulls', 'Invalid Non-Numeric', 'Out-of-Range Clamped']].to_numpy().sum()):,}")
k4.metric("Features Engineered", f"{len(ENGINEERED_COLS)}")

with st.expander("Validation Audit & Cleaned Data Preview", expanded=False):
    st.dataframe(audit_df, width="stretch", hide_index=True)
    st.dataframe(cleaned_df.head(10), width="stretch", hide_index=True)

st.subheader("2. Pre-Prediction Summary Statistics & Visuals")

stat_col, viz1_col, viz2_col = st.columns([1.15, 1.0, 1.0], gap="medium")

with stat_col:
    with st.container(border=True):
        st.markdown("**Descriptive Statistics (Cleaned Inputs)**")
        desc_df = cleaned_df[["age", "rating", "positive_feedback_count", "high_rating"]].describe().round(2)
        st.dataframe(desc_df, width="stretch")

with viz1_col:
    with st.container(border=True):
        rating_dist = cleaned_df["rating"].value_counts().sort_index().reset_index()
        rating_dist.columns = ["rating", "count"]
        fig_r = px.bar(
            rating_dist,
            x="rating",
            y="count",
            title="Uploaded Rating Distribution",
            template="plotly_white",
            color_discrete_sequence=["#1D3557"],
        )
        fig_r.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=300)
        st.plotly_chart(fig_r, width="stretch")

with viz2_col:
    with st.container(border=True):
        dept_dist = cleaned_df["department_name"].value_counts().reset_index()
        dept_dist.columns = ["department_name", "count"]
        fig_d = px.bar(
            dept_dist,
            x="department_name",
            y="count",
            title="Uploaded Department Breakdown",
            template="plotly_white",
            color_discrete_sequence=["#2A9D8F"],
        )
        fig_d.update_layout(margin=dict(l=10, r=10, t=40, b=10), height=300)
        st.plotly_chart(fig_d, width="stretch")

st.subheader("3. Generate Batch Predictions")

if st.button("Run Batch Predictions", type="primary"):
    X_batch = cleaned_df[ENGINEERED_COLS]
    if pipe is not None:
        try:
            probs = pipe.predict_proba(X_batch)[:, 1]
        except Exception as exc:
            st.warning(f"Pipeline feature mismatch ({exc}); using fallback scorer.")
            probs = np.where(X_batch["rating"] >= 4, 0.92, np.where(X_batch["rating"] == 3, 0.22, 0.14))
    else:
        base_p = np.where(X_batch["rating"] >= 4, 0.92, np.where(X_batch["rating"] == 3, 0.22, 0.14))
        probs = np.clip(base_p + np.clip(X_batch["log_feedback"] * 0.015, 0.0, 0.05), 0.01, 0.99)

    preds = (probs >= decision_thresh).astype(int)
    results_df = cleaned_df.copy()
    results_df["predicted_recommended"] = preds
    results_df["prob_recommended"] = np.round(probs, 4)
    results_df["confidence_score"] = np.round(
        np.clip(np.abs(probs - decision_thresh) / max(decision_thresh, 1.0 - decision_thresh), 0.0, 1.0), 4
    )

    p1, p2, p3 = st.columns(3)
    p1.metric("Predicted Recommended (1)", f"{int((preds == 1).sum()):,} ({(preds == 1).mean():.1%})")
    p2.metric("Predicted Not Rec. (0)", f"{int((preds == 0).sum()):,} ({(preds == 0).mean():.1%})")
    p3.metric("Mean Confidence Score", f"{results_df['confidence_score'].mean():.1%}")

    st.dataframe(results_df.head(50), width="stretch", height=360, hide_index=True)

    st.download_button(
        label="Download Predictions CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name=f"predicted_{uploaded_csv.name}",
        mime="text/csv",
    )