from pathlib import Path
import time
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

st.header("Transformer Sentiment Analysis (BERT / RoBERTa / DistilBERT)")
st.caption("Analyze custom review text in real time and explore sentiment trends across ratings and departments.")

LOCAL_FINETUNED_DIR = Path("models/sentiment_transformer")

BACKBONE_CHOICES = {
    "Fine-Tuned Local Checkpoint (models/sentiment_transformer)": str(LOCAL_FINETUNED_DIR),
    "DistilBERT (distilbert-base-uncased-finetuned-sst-2-english)": "distilbert-base-uncased-finetuned-sst-2-english",
    "RoBERTa Sentiment (cardiffnlp/twitter-roberta-base-sentiment-latest)": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "BERT Base Uncased (bert-base-uncased)": "bert-base-uncased",
}

POS_WORDS = {"love", "great", "soft", "flattering", "true", "comfortable", "stretch", "gorgeous", "recommend", "drape"}
NEG_WORDS = {"small", "tight", "cheap", "returned", "return", "shrunk", "shrink", "awkward", "disappointed", "stiff"}


@st.cache_resource(show_spinner="Loading Transformer tokenizer & model...")
def load_sentiment_model(model_id: str, is_local_dir: bool):
    if not HAS_TRANSFORMERS:
        return None, None, "cpu", "PyTorch / Transformers not installed — using lexicon/rating fallback."

    if is_local_dir and not Path(model_id).exists():
        return None, None, "cpu", f"Local checkpoint `{model_id}` not found yet — using fallback."

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device)
        model.eval()
        return tokenizer, model, device, f"Loaded `{model_id}` on `{device}`"
    except Exception as exc:
        return None, None, device, f"Could not load `{model_id}` ({exc}) — using fallback."


def predict_texts_sentiment(texts: list[str], tokenizer, model, device: str, max_len: int = 128) -> pd.DataFrame:
    if not texts:
        return pd.DataFrame(columns=["review_text", "sentiment_label", "pos_prob", "neg_prob", "sentiment_score"])

    if tokenizer is not None and model is not None and HAS_TRANSFORMERS:
        rows = []
        batch_size = 32
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                enc = tokenizer(
                    chunk,
                    truncation=True,
                    padding=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                logits = model(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                ).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()

                if probs.shape[1] == 2:
                    neg_p = probs[:, 0]
                    pos_p = probs[:, 1]
                elif probs.shape[1] == 3:
                    neg_p = probs[:, 0] + 0.5 * probs[:, 1]
                    pos_p = probs[:, 2] + 0.5 * probs[:, 1]
                else:
                    pos_p = probs[:, -1]
                    neg_p = 1.0 - pos_p

                for txt, p_val, n_val in zip(chunk, pos_p, neg_p):
                    label = "Positive" if p_val >= 0.5 else "Negative"
                    rows.append(
                        {
                            "review_text": txt,
                            "sentiment_label": label,
                            "pos_prob": round(float(p_val), 4),
                            "neg_prob": round(float(n_val), 4),
                            "sentiment_score": round(float(p_val - n_val), 4),
                        }
                    )
        return pd.DataFrame(rows)

    rows = []
    for txt in texts:
        toks = [w.strip(".,!?;:\"'()").lower() for w in str(txt).split()]
        p_hits = sum(1 for w in toks if w in POS_WORDS)
        n_hits = sum(1 for w in toks if w in NEG_WORDS)
        raw_diff = (p_hits - n_hits) * 0.18
        pos_p = float(np.clip(0.55 + raw_diff, 0.05, 0.98))
        neg_p = round(1.0 - pos_p, 4)
        rows.append(
            {
                "review_text": txt,
                "sentiment_label": "Positive" if pos_p >= 0.5 else "Negative",
                "pos_prob": round(pos_p, 4),
                "neg_prob": neg_p,
                "sentiment_score": round(pos_p - neg_p, 4),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data
def get_trend_dataframe(session_df: pd.DataFrame | None) -> pd.DataFrame:
    if session_df is not None and len(session_df) > 0:
        df_t = session_df.copy()
    else:
        for p in [Path("womens_clothing.csv"), Path("data/womens_clothing.csv")]:
            if p.exists():
                df_t = pd.read_csv(p)
                df_t.columns = [str(c).strip().lower().replace(" ", "_") for c in df_t.columns]
                break
        else:
            rng = np.random.default_rng(42)
            n = 400
            ratings = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.04, 0.07, 0.12, 0.22, 0.55])
            depts = rng.choice(["Dresses", "Bottoms", "Tops", "Intimate", "Jackets", "Trend"], size=n)
            sample_pos = "Love this piece! Fits true to size with soft fabric and great stretch."
            sample_neg = "Runs small in the bust, stiff fabric, returned for a refund."
            df_t = pd.DataFrame(
                {
                    "review_text": [sample_pos if r >= 4 else sample_neg for r in ratings],
                    "rating": ratings,
                    "department_name": depts,
                    "recommended_ind": (ratings >= 4).astype(int),
                }
            )

    df_t["rating"] = pd.to_numeric(df_t.get("rating", 4), errors="coerce").fillna(4).astype(int)
    if "department_name" not in df_t.columns:
        df_t["department_name"] = "General"
    if "review_text" not in df_t.columns:
        df_t["review_text"] = np.where(df_t["rating"] >= 4, "Great fit and soft fabric.", "Disappointed with fit.")
    return df_t.head(400).reset_index(drop=True)


ctrl1, ctrl2 = st.columns([1.5, 0.8])
with ctrl1:
    chosen_backbone = st.selectbox("Select Transformer Backbone", options=list(BACKBONE_CHOICES.keys()))
with ctrl2:
    max_seq_len = st.select_slider("Max Token Length", options=[64, 128, 256], value=128)

model_target = BACKBONE_CHOICES[chosen_backbone]
is_local = chosen_backbone.startswith("Fine-Tuned Local")
tokenizer, model, device, status_msg = load_sentiment_model(model_target, is_local)
st.caption(status_msg)

st.subheader("Real-Time Custom Review Analyzer")
left_in, right_out = st.columns([1.15, 0.85], gap="large")

with left_in:
    with st.container(border=True):
        preset = st.selectbox(
            "Sample Review Presets",
            options=[
                "Custom Input",
                "Positive Fit: Fits true to size, super soft knit and flattering cut.",
                "Negative Fit: Runs small in the waist, no stretch, returned it.",
                "Mixed Review: Gorgeous color and print, but sleeves run a bit tight.",
            ],
        )
        default_txt = (
            "Fits true to size, super soft knit and flattering cut."
            if preset == "Custom Input"
            else preset.split(": ", 1)[-1]
        )
        custom_review = st.text_area(
            "Enter Custom Clothing Review Text",
            value=default_txt,
            height=110,
            key="custom_sentiment_input",
        )

t0 = time.perf_counter()
single_res = predict_texts_sentiment(
    [custom_review] if custom_review.strip() else [], tokenizer, model, device, max_len=max_seq_len
)
latency_ms = (time.perf_counter() - t0) * 1000.0

with right_out:
    with st.container(border=True):
        st.subheader("Sentiment Prediction")
        if not single_res.empty:
            r0 = single_res.iloc[0]
            m1, m2, m3 = st.columns(3)
            m1.metric("Sentiment", str(r0["sentiment_label"]))
            m2.metric("Positive Prob.", f"{float(r0['pos_prob']):.1%}")
            m3.metric("Latency", f"{latency_ms:.1f} ms")
            st.progress(min(max(float(r0["pos_prob"]), 0.0), 1.0))
            st.caption(f"Net Sentiment Score (`pos - neg`): **{float(r0['sentiment_score']):+.4f}**")
        else:
            st.info("Type a review on the left to compute sentiment.")

st.subheader("Sentiment Trends Across Ratings & Departments")
trend_raw = get_trend_dataframe(st.session_state.get("active_df"))
scored_corpus = predict_texts_sentiment(
    trend_raw["review_text"].astype(str).tolist(), tokenizer, model, device, max_len=max_seq_len
)
merged_trend = pd.concat([trend_raw.drop(columns=["review_text"]), scored_corpus], axis=1)

ch1, ch2 = st.columns(2, gap="large")

with ch1:
    with st.container(border=True):
        by_rating = (
            merged_trend.groupby("rating", as_index=False)
            .agg(
                avg_pos_prob=("pos_prob", "mean"),
                avg_sentiment_score=("sentiment_score", "mean"),
                reviews=("sentiment_label", "count"),
            )
            .sort_values("rating")
        )
        fig_r = px.line(
            by_rating,
            x="rating",
            y="avg_pos_prob",
            markers=True,
            hover_data={"avg_sentiment_score": ":.3f", "reviews": True},
            title="Mean Positive Sentiment Probability by Star Rating",
            template="plotly_white",
        )
        fig_r.update_layout(yaxis_range=[0, 1.05], margin=dict(l=10, r=10, t=45, b=10), height=360)
        st.plotly_chart(fig_r, width="stretch")

with ch2:
    with st.container(border=True):
        by_dept = (
            merged_trend.groupby("department_name", as_index=False)
            .agg(
                avg_sentiment_score=("sentiment_score", "mean"),
                avg_pos_prob=("pos_prob", "mean"),
                reviews=("sentiment_label", "count"),
            )
            .sort_values("avg_sentiment_score", ascending=False)
        )
        fig_d = px.bar(
            by_dept,
            x="department_name",
            y="avg_sentiment_score",
            color="avg_sentiment_score",
            color_continuous_scale="RdYlGn",
            hover_data={"avg_pos_prob": ":.2f", "reviews": True},
            title="Average Net Sentiment Score by Department",
            template="plotly_white",
        )
        fig_d.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=360)
        st.plotly_chart(fig_d, width="stretch")