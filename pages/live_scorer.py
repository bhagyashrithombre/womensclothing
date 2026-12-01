from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

st.header("Multi-Model Predictor & Visual Explanations")

NUM_COLS = [
    "age",
    "rating",
    "positive_feedback_count",
    "high_rating",
    "log_feedback",
    "rating_x_age",
]
CAT_COLS = ["department_name"]
ALL_COLS = NUM_COLS + CAT_COLS

MODEL_SPECS = {
    "Random Forest (Tuned)": {
        "joblib_candidates": [
            Path("models/best_recommended_rf_pipeline.joblib"),
            Path("best_recommended_rf_pipeline.joblib"),
        ],
        "estimator": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    },
    "Logistic Regression (L2)": {
        "joblib_candidates": [
            Path("models/best_recommended_lr_pipeline.joblib"),
            Path("best_recommended_lr_pipeline.joblib"),
        ],
        "estimator": LogisticRegression(
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
    },
    "Gradient Boosting (Early Stop)": {
        "joblib_candidates": [
            Path("models/best_recommended_gb_pipeline.joblib"),
            Path("best_recommended_gb_pipeline.joblib"),
        ],
        "estimator": GradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=2,
            subsample=0.80,
            n_estimators=250,
            n_iter_no_change=12,
            validation_fraction=0.15,
            tol=1e-4,
            random_state=42,
        ),
    },
    "SVM (Linear, C=0.1)": {
        "joblib_candidates": [
            Path("models/best_recommended_svm_pipeline.joblib"),
            Path("best_recommended_svm_pipeline.joblib"),
        ],
        "estimator": SVC(
            kernel="linear",
            C=0.1,
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    },
}


def make_features(age: int, rating: int, pos_feedback: int, dept: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [int(age)],
            "rating": [int(rating)],
            "positive_feedback_count": [int(pos_feedback)],
            "department_name": [str(dept)],
            "high_rating": [int(int(rating) >= 4)],
            "log_feedback": [float(np.log1p(max(0, int(pos_feedback))))],
            "rating_x_age": [int(int(rating) * int(age))],
        }
    )[ALL_COLS]


@st.cache_data
def get_reference_training_data(session_df: pd.DataFrame | None) -> tuple[pd.DataFrame, np.ndarray]:
    req = {"age", "rating", "positive_feedback_count", "department_name", "recommended_ind"}
    if session_df is not None and req.issubset(set(session_df.columns)):
        sub = session_df.dropna(subset=list(req)).copy()
        if len(sub) >= 30 and sub["recommended_ind"].nunique() == 2:
            df_x = pd.DataFrame(
                {
                    "age": pd.to_numeric(sub["age"], errors="coerce").fillna(35).astype(int),
                    "rating": pd.to_numeric(sub["rating"], errors="coerce").fillna(4).astype(int),
                    "positive_feedback_count": (
                        pd.to_numeric(sub["positive_feedback_count"], errors="coerce")
                        .fillna(0)
                        .clip(lower=0)
                        .astype(int)
                    ),
                    "department_name": sub["department_name"].astype(str),
                }
            )
            df_x["high_rating"] = (df_x["rating"] >= 4).astype(int)
            df_x["log_feedback"] = np.log1p(df_x["positive_feedback_count"])
            df_x["rating_x_age"] = df_x["rating"] * df_x["age"]
            y_out = pd.to_numeric(sub["recommended_ind"], errors="coerce").fillna(0).astype(int).to_numpy()
            return df_x[ALL_COLS], y_out

    rng = np.random.default_rng(42)
    n = 1500
    age = rng.integers(18, 85, size=n)
    rating = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.0373, 0.0660, 0.1187, 0.2160, 0.5620])
    pos_fb = rng.poisson(lam=2.5, size=n)
    dept = rng.choice(
        ["Dresses", "Bottoms", "Trend", "Tops", "Intimate", "Jackets"],
        size=n,
        p=[277 / 1500, 259 / 1500, 248 / 1500, 245 / 1500, 243 / 1500, 228 / 1500],
    )
    prob_rec = np.where(rating >= 4, 0.958, np.where(rating == 3, 0.191, 0.145))
    y_sim = rng.binomial(1, prob_rec)
    df_sim = pd.DataFrame(
        {
            "age": age,
            "rating": rating,
            "positive_feedback_count": pos_fb,
            "department_name": dept,
            "high_rating": (rating >= 4).astype(int),
            "log_feedback": np.log1p(pos_fb),
            "rating_x_age": rating * age,
        }
    )[ALL_COLS]
    return df_sim, y_sim


@st.cache_resource
def load_or_build_model(model_name: str, data_sig: int, X_ref: pd.DataFrame, y_ref: np.ndarray):
    spec = MODEL_SPECS[model_name]
    for path in spec["joblib_candidates"]:
        if path.exists():
            return joblib.load(path), f"Loaded saved artifact: `{path}`"

    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
        ]
    )
    pipe = Pipeline([("prep", prep), ("clf", spec["estimator"])])
    pipe.fit(X_ref, y_ref)
    return pipe, "Fitted in-memory reference pipeline (export `.joblib` to `models/` to skip fitting)"


def get_transformed_feature_names(pipe: Pipeline) -> list[str]:
    names = list(NUM_COLS)
    try:
        prep = pipe.named_steps.get("prep")
        if prep is not None and "cat" in prep.named_transformers_:
            ohe = prep.named_transformers_["cat"]
            names.extend(list(ohe.get_feature_names_out(CAT_COLS)))
    except Exception:
        pass
    return names


def compute_local_attribution(
    pipe: Pipeline, row_df: pd.DataFrame, X_ref: pd.DataFrame, model_name: str
) -> tuple[pd.DataFrame, str]:
    clf = pipe.named_steps.get("clf")
    prep = pipe.named_steps.get("prep")

    if HAS_SHAP and prep is not None and clf is not None:
        try:
            X_row_t = prep.transform(row_df)
            X_ref_t = prep.transform(X_ref.iloc[:200])
            if hasattr(X_row_t, "toarray"):
                X_row_t = X_row_t.toarray()
            if hasattr(X_ref_t, "toarray"):
                X_ref_t = X_ref_t.toarray()

            feat_names = get_transformed_feature_names(pipe)
            if isinstance(clf, (RandomForestClassifier, GradientBoostingClassifier)):
                explainer = shap.TreeExplainer(clf)
                sv = explainer.shap_values(X_row_t)
                if isinstance(sv, list):
                    vals = np.asarray(sv[1] if len(sv) > 1 else sv[0])[0]
                else:
                    arr = np.asarray(sv)
                    vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]
                if len(vals) == len(feat_names):
                    df_att = pd.DataFrame({"feature": feat_names, "attribution": vals})
                    df_att = df_att.reindex(df_att["attribution"].abs().sort_values(ascending=False).index)
                    return df_att.head(8), "SHAP (TreeExplainer — Class 1)"
            elif isinstance(clf, LogisticRegression):
                explainer = shap.LinearExplainer(clf, X_ref_t)
                vals = np.asarray(explainer.shap_values(X_row_t))[0]
                if len(vals) == len(feat_names):
                    df_att = pd.DataFrame({"feature": feat_names, "attribution": vals})
                    df_att = df_att.reindex(df_att["attribution"].abs().sort_values(ascending=False).index)
                    return df_att.head(8), "SHAP (LinearExplainer — Class 1 Log-Odds)"
        except Exception:
            pass

    base_prob = float(pipe.predict_proba(row_df)[0, 1])
    shifts = []
    for col in ALL_COLS:
        perturbed = row_df.copy()
        if col in NUM_COLS:
            perturbed[col] = float(X_ref[col].median())
        else:
            perturbed[col] = str(X_ref[col].mode().iloc[0])
        alt_prob = float(pipe.predict_proba(perturbed)[0, 1])
        shifts.append({"feature": col, "attribution": round(base_prob - alt_prob, 4)})

    df_local = pd.DataFrame(shifts)
    df_local = df_local.reindex(df_local["attribution"].abs().sort_values(ascending=False).index)
    mode_label = (
        f"Local LIME-Style Probability Shift ({model_name})"
        if not HAS_SHAP
        else f"Local Probability Shift ({model_name})"
    )
    return df_local.head(8), mode_label


default_model = st.session_state.get("selected_model", "Random Forest (Tuned)")
if default_model not in MODEL_SPECS:
    default_model = "Random Forest (Tuned)"

ctrl_top1, ctrl_top2 = st.columns([1.3, 1.0])
with ctrl_top1:
    chosen_model = st.selectbox(
        "Select Pre-Trained Model",
        options=list(MODEL_SPECS.keys()),
        index=list(MODEL_SPECS.keys()).index(default_model),
    )
    st.session_state["selected_model"] = chosen_model

with ctrl_top2:
    threshold = st.slider("Decision Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

X_ref, y_ref = get_reference_training_data(st.session_state.get("active_df"))
data_sig = int(pd.util.hash_pandas_object(X_ref, index=False).sum() + y_ref.sum())
pipe, model_status = load_or_build_model(chosen_model, data_sig, X_ref, y_ref)
st.caption(model_status)

left_col, right_col = st.columns([1.0, 1.2], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("Customer & Review Attributes")
        age = st.slider("Customer Age", min_value=18, max_value=85, value=38)
        rating = st.select_slider("Star Rating", options=[1, 2, 3, 4, 5], value=5)
        pos_feedback = st.number_input("Positive Feedback Count", min_value=0, max_value=300, value=3)
        dept = st.selectbox(
            "Department",
            options=["Dresses", "Bottoms", "Tops", "Intimate", "Jackets", "Trend"],
        )
        review_note = st.text_area(
            "Customer Review Text (Context Note)",
            value="Fits true to size with soft fabric and great stretch.",
            height=85,
        )

row_features = make_features(age, rating, pos_feedback, dept)
probs_both = pipe.predict_proba(row_features)[0]
prob_not_rec = float(probs_both[0])
prob_rec = float(probs_both[1])
pred_class = int(prob_rec >= threshold)
confidence_score = float(np.clip(abs(prob_rec - threshold) / max(threshold, 1.0 - threshold), 0.0, 1.0))

with right_col:
    with st.container(border=True):
        st.subheader("Prediction & Confidence Scores")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class", "Recommended (1)" if pred_class == 1 else "Not Rec. (0)")
        m2.metric("P(Recommended = 1)", f"{prob_rec:.1%}")
        m3.metric("Confidence Score", f"{confidence_score:.1%}")

        st.progress(min(max(prob_rec, 0.0), 1.0))
        st.caption(
            f"Class Breakdown — Recommended (1): **{prob_rec:.2%}** | "
            f"Not Recommended (0): **{prob_not_rec:.2%}** (Threshold: `{threshold:.2f}`)"
        )

        st.subheader("Visual Explanation (SHAP / Local Attribution)")
        att_df, exp_method = compute_local_attribution(pipe, row_features, X_ref, chosen_model)
        st.caption(f"Method: **{exp_method}**")

        plot_df = att_df.iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        bar_colors = ["#2A9D8F" if v >= 0 else "#E63946" for v in plot_df["attribution"]]
        ax.barh(plot_df["feature"], plot_df["attribution"], color=bar_colors, alpha=0.9)
        ax.axvline(0.0, color="#222222", linewidth=1.0)
        ax.set_xlabel("Attribution Impact (+ toward Rec=1 / - toward Rec=0)")
        ax.set_title(f"{chosen_model} — Local Feature Contributions")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")

        st.dataframe(att_df.reset_index(drop=True), width="stretch", hide_index=True)