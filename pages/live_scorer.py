from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.header("Interactive Real-Time Scorer & Live Chart")
st.caption("Adjust dropdowns, sliders, and text inputs to update predictions and visualizations in real time.")

MODEL_PATHS = [
    Path("models/best_recommended_rf_pipeline.joblib"),
    Path("best_recommended_rf_pipeline.joblib"),
]

POSITIVE_CUES = {"love", "great", "soft", "flattering", "true", "comfortable", "stretch", "recommend", "gorgeous"}
NEGATIVE_CUES = {"small", "tight", "cheap", "returned", "return", "shrunk", "shrink", "awkward", "worthless", "disappointed"}

@st.cache_resource
def load_pipeline():
    for path in MODEL_PATHS:
        if path.exists():
            return joblib.load(path), str(path)
    return None, None

def compute_features(age: int, rating: int, pos_feedback: int, dept: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [age],
            "rating": [rating],
            "positive_feedback_count": [pos_feedback],
            "department_name": [dept],
            "high_rating": [int(rating >= 4)],
            "log_feedback": [float(np.log1p(max(0, pos_feedback)))],
            "rating_x_age": [int(rating * age)],
        }
    )

def predict_prob(pipe, feat_df: pd.DataFrame, threshold: float) -> tuple[float, int]:
    if pipe is not None:
        try:
            prob = float(pipe.predict_proba(feat_df)[0, 1])
            return prob, int(prob >= threshold)
        except Exception:
            pass
    rating_val = int(feat_df["rating"].iloc[0])
    fb_val = float(feat_df["log_feedback"].iloc[0])
    base = 0.92 if rating_val >= 4 else (0.22 if rating_val == 3 else 0.14)
    prob = float(np.clip(base + min(0.05, fb_val * 0.015), 0.01, 0.99))
    return prob, int(prob >= threshold)

def score_review_text(text: str) -> tuple[int, list[str], list[str]]:
    tokens = [w.strip(".,!?;:\"'()").lower() for w in text.split()]
    pos_hits = [w for w in tokens if w in POSITIVE_CUES]
    neg_hits = [w for w in tokens if w in NEGATIVE_CUES]
    net_score = len(pos_hits) - len(neg_hits)
    return net_score, pos_hits, neg_hits

# Initialize session defaults once
st.session_state.setdefault("w_age", 36)
st.session_state.setdefault("w_rating", 5)
st.session_state.setdefault("w_feedback", 3)
st.session_state.setdefault("w_dept", "Dresses")
st.session_state.setdefault("w_threshold", 0.50)
st.session_state.setdefault("w_review_text", "Fits true to size with soft fabric and great stretch.")
st.session_state.setdefault("w_keyword_highlight", "stretch")
st.session_state.setdefault("score_history", [])

pipe, loaded_model_path = load_pipeline()

def record_interaction_callback():
    """Runs whenever a user changes a widget to refresh engineered state & log history."""
    age_v = int(st.session_state["w_age"])
    rating_v = int(st.session_state["w_rating"])
    fb_v = int(st.session_state["w_feedback"])
    dept_v = str(st.session_state["w_dept"])
    thresh_v = float(st.session_state["w_threshold"])
    txt_v = str(st.session_state["w_review_text"])

    feats = compute_features(age_v, rating_v, fb_v, dept_v)
    prob_v, pred_v = predict_prob(pipe, feats, thresh_v)
    net_txt, _, _ = score_review_text(txt_v)

    st.session_state["last_features"] = feats
    st.session_state["last_prob"] = prob_v
    st.session_state["last_pred"] = pred_v
    st.session_state["last_text_score"] = net_txt

    history = st.session_state["score_history"]
    history.append(
        {
            "Department": dept_v,
            "Age": age_v,
            "Rating": rating_v,
            "Feedback": fb_v,
            "Prob_Rec": round(prob_v, 4),
            "Pred": pred_v,
            "Text_Net": net_txt,
        }
    )
    st.session_state["score_history"] = history[-8:]

def reset_defaults_callback():
    """Callback to reset interactive widgets back to default values."""
    st.session_state["w_age"] = 36
    st.session_state["w_rating"] = 5
    st.session_state["w_feedback"] = 3
    st.session_state["w_dept"] = "Dresses"
    st.session_state["w_threshold"] = 0.50
    st.session_state["w_review_text"] = "Fits true to size with soft fabric and great stretch."
    st.session_state["w_keyword_highlight"] = "stretch"
    record_interaction_callback()

if "last_prob" not in st.session_state:
    record_interaction_callback()

if loaded_model_path:
    st.success(f"Connected to pipeline: `{loaded_model_path}`")
else:
    st.info("Using fallback estimator (export `models/best_recommended_rf_pipeline.joblib` to use your fitted pipeline).")

# --- Interactive Widgets (Dropdowns, Sliders & Text Inputs with Callbacks) ---
left_panel, right_panel = st.columns([1.05, 1.15], gap="large")

with left_panel:
    with st.container(border=True):
        st.subheader("Interactive Controls")

        st.selectbox(
            "Department Dropdown",
            options=["Dresses", "Bottoms", "Tops", "Intimate", "Jackets", "Trend"],
            key="w_dept",
            on_change=record_interaction_callback,
        )

        st.select_slider(
            "Star Rating Slider",
            options=[1, 2, 3, 4, 5],
            key="w_rating",
            on_change=record_interaction_callback,
        )

        st.slider(
            "Customer Age Slider",
            min_value=18,
            max_value=85,
            key="w_age",
            on_change=record_interaction_callback,
        )

        st.slider(
            "Positive Feedback Count Slider",
            min_value=0,
            max_value=100,
            key="w_feedback",
            on_change=record_interaction_callback,
        )

        st.slider(
            "Decision Threshold Slider",
            min_value=0.10,
            max_value=0.90,
            step=0.05,
            key="w_threshold",
            on_change=record_interaction_callback,
        )

        st.text_input(
            "Highlight Keyword Text Input",
            key="w_keyword_highlight",
            on_change=record_interaction_callback,
        )

        st.text_area(
            "Customer Review Text Input",
            height=90,
            key="w_review_text",
            on_change=record_interaction_callback,
        )

        st.button("Reset Controls", on_click=reset_defaults_callback, width="stretch")

# --- Live Prediction & Dynamic Visualization ---
with right_panel:
    with st.container(border=True):
        st.subheader("Live Prediction & Dynamic Chart")

        cur_prob = float(st.session_state["last_prob"])
        cur_pred = int(st.session_state["last_pred"])
        cur_txt_score = int(st.session_state["last_text_score"])
        cur_feats = st.session_state["last_features"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Recommendation", "Recommended (1)" if cur_pred == 1 else "Not Rec. (0)")
        m2.metric("Predicted Prob.", f"{cur_prob:.1%}")
        m3.metric("Review Cue Score", f"{cur_txt_score:+d}")
        st.progress(min(max(cur_prob, 0.0), 1.0))

        # Keyword match check from text input
        kw = st.session_state["w_keyword_highlight"].strip().lower()
        rev_lower = st.session_state["w_review_text"].lower()
        if kw:
            kw_count = rev_lower.count(kw)
            st.caption(f"Keyword `{kw}` appears **{kw_count}** time(s) in the current review text.")

        # Dynamic bar chart reacting to current inputs
        signal_names = [
            "Rating (norm)",
            "High Rating (>=4)",
            "Log Feedback",
            "Age (norm)",
            "Text Cue Net",
        ]
        signal_vals = [
            float(st.session_state["w_rating"]) / 5.0,
            float(cur_feats["high_rating"].iloc[0]),
            min(1.0, float(cur_feats["log_feedback"].iloc[0]) / 4.6),
            (float(st.session_state["w_age"]) - 18.0) / 67.0,
            float(np.clip((cur_txt_score + 3) / 6.0, 0.0, 1.0)),
        ]

        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        colors = ["#2A9D8F" if v >= 0.5 else "#1D3557" for v in signal_vals]
        ax.barh(signal_names[::-1], signal_vals[::-1], color=colors[::-1], alpha=0.9)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Normalized Input Signal Strength (0–1)")
        ax.set_title(f"Live Feature Signals — {st.session_state['w_dept']} (p={cur_prob:.2f})")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig, width="stretch")

st.subheader("Recent Interactive Prediction Log (Session State)")
hist_df = pd.DataFrame(st.session_state["score_history"])
if not hist_df.empty:
    st.dataframe(hist_df.iloc[::-1], width="stretch", hide_index=True)