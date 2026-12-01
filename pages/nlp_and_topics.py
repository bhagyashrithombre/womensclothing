import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

st.header("Review NLP, TF-IDF N-Grams & LDA Topics")

DEFAULT_REVIEWS = pd.DataFrame(
    {
        "review_text": [
            "Love this dress! Fits true to size and fabric has great stretch for dancing all night.",
            "Super soft knit top, flattering cut, true to size, comfortable all day.",
            "Gorgeous color and drape, fits true to size, great quality blouse for work.",
            "Stretchy denim and flattering silhouette, soft fabric, love the fit.",
            "Nice length and comfortable material, great color and easy everyday wear.",
            "Runs small in the bust and waist, had to size up, no stretch at all.",
            "Material feels cheap and sheer, awkward fit around shoulders, returned it.",
            "Not worth the price, stiff fabric and tight sleeves, disappointed with quality.",
            "Shrinks after wash and loses shape, returned for a refund immediately.",
            "Weird cut around waist and thin material, uncomfortable fit, sent back.",
        ],
        "recommended_ind": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        "rating": [5, 5, 5, 4, 4, 2, 2, 1, 1, 2],
    }
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "with", "at", "by", "from", "as", "it", "its",
    "this", "that", "these", "those", "i", "me", "my", "we", "our", "you", "your",
    "has", "have", "had", "do", "does", "did", "not", "no", "so", "very", "all", "after",
}


def clean_review_str(text: str) -> str:
    s = re.sub(r"<[^>]+>", " ", str(text).lower())
    toks = [t for t in re.findall(r"[a-z]{2,}", s) if t not in STOPWORDS]
    return " ".join(toks)


@st.cache_data
def get_review_corpus(session_df: pd.DataFrame | None) -> pd.DataFrame:
    if session_df is not None and "review_text" in session_df.columns:
        sub = session_df.copy()
        sub["review_text"] = sub["review_text"].fillna("").astype(str)
        sub = sub[sub["review_text"].str.strip().str.len() > 0]
        if len(sub) >= 4:
            if "recommended_ind" not in sub.columns:
                if "rating" in sub.columns:
                    sub["recommended_ind"] = (pd.to_numeric(sub["rating"], errors="coerce") >= 4).astype(int)
                else:
                    sub["recommended_ind"] = [1 if i % 2 == 0 else 0 for i in range(len(sub))]
            else:
                sub["recommended_ind"] = pd.to_numeric(sub["recommended_ind"], errors="coerce").fillna(1).astype(int)

            if "rating" not in sub.columns:
                sub["rating"] = np.where(sub["recommended_ind"] == 1, 5, 2)
            else:
                sub["rating"] = pd.to_numeric(sub["rating"], errors="coerce").fillna(4).astype(int)
            return sub[["review_text", "recommended_ind", "rating"]].reset_index(drop=True)
    return DEFAULT_REVIEWS.copy()


def compute_ngrams_for_subset(df_sub: pd.DataFrame, neutral_ratio_cutoff: float):
    pos_docs = df_sub.loc[df_sub["recommended_ind"] == 1, "review_text"].astype(str).tolist()
    neg_docs = df_sub.loc[df_sub["recommended_ind"] == 0, "review_text"].astype(str).tolist()

    if not pos_docs or not neg_docs:
        all_docs = df_sub["review_text"].astype(str).tolist()
        vec = TfidfVectorizer(ngram_range=(1, 3), stop_words="english", token_pattern=r"(?u)\b[a-z][a-z]+\b")
        X = vec.fit_transform(all_docs)
        terms = vec.get_feature_names_out()
        scores = np.asarray(X.mean(axis=0)).ravel()
        top_idx = np.argsort(scores)[::-1][:10]
        ranked = [(str(terms[i]), float(scores[i])) for i in top_idx if scores[i] > 0]
        return ranked, [], []

    vec = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\b[a-z][a-z]+\b")
    X = vec.fit_transform(pos_docs + neg_docs)
    terms = np.array(vec.get_feature_names_out())

    n_p = len(pos_docs)
    pos_mean = np.asarray(X[:n_p].mean(axis=0)).ravel()
    neg_mean = np.asarray(X[n_p:].mean(axis=0)).ravel()

    max_w = np.maximum(pos_mean, neg_mean)
    min_w = np.minimum(pos_mean, neg_mean)
    diff_pos = pos_mean - neg_mean
    diff_neg = neg_mean - pos_mean

    is_neutral = (max_w == 0) | ((min_w / (max_w + 1e-12)) > neutral_ratio_cutoff)
    pos_ranked = sorted(
        [(t, float(s)) for t, s, neu in zip(terms, diff_pos, is_neutral) if (not neu) and s > 0],
        key=lambda x: x[1],
        reverse=True,
    )[:10]
    neg_ranked = sorted(
        [(t, float(s)) for t, s, neu in zip(terms, diff_neg, is_neutral) if (not neu) and s > 0],
        key=lambda x: x[1],
        reverse=True,
    )[:10]
    neutral_list = terms[is_neutral].tolist()
    return pos_ranked, neg_ranked, neutral_list


def fit_lda_for_subset(docs: list[str], n_topics: int) -> pd.DataFrame:
    cleaned = [clean_review_str(d) for d in docs]
    cv = CountVectorizer(ngram_range=(1, 2), min_df=1)
    dtm = cv.fit_transform(cleaned)
    vocab = cv.get_feature_names_out()

    if len(vocab) == 0:
        return pd.DataFrame([{"Topic": "Topic 1", "Top Terms": "No tokens after filtering", "Top Weights": "0.00"}])

    k_eff = min(n_topics, max(1, dtm.shape[0]))
    lda = LatentDirichletAllocation(
        n_components=k_eff, max_iter=20, learning_method="batch", random_state=42
    ).fit(dtm)

    rows = []
    for idx, comp in enumerate(lda.components_):
        top_ids = np.argsort(comp)[::-1][:6]
        rows.append(
            {
                "Topic": f"Topic {idx + 1}",
                "Top Terms": ", ".join(vocab[i] for i in top_ids),
                "Top Weights": ", ".join(f"{comp[i]:.2f}" for i in top_ids),
            }
        )
    return pd.DataFrame(rows)


corpus_df = get_review_corpus(st.session_state.get("active_df"))


def reset_nlp_filters_callback():
    st.session_state["nlp_rec_filter"] = ["Recommended (1)", "Not Recommended (0)"]
    st.session_state["nlp_rating_range"] = (1, 5)
    st.session_state["nlp_search_query"] = ""


@st.fragment
def nlp_filtered_explorer(df_reviews: pd.DataFrame):
    with st.container(border=True):
        st.subheader("Dynamic Review Filters & Search")
        f1, f2, f3, f4 = st.columns([1.15, 1.0, 1.25, 0.65])
        with f1:
            rec_choices = st.multiselect(
                "Recommendation Status",
                options=["Recommended (1)", "Not Recommended (0)"],
                default=["Recommended (1)", "Not Recommended (0)"],
                key="nlp_rec_filter",
            )
        with f2:
            r_range = st.slider(
                "Rating Range",
                min_value=1,
                max_value=5,
                value=(1, 5),
                key="nlp_rating_range",
            )
        with f3:
            kw_search = st.text_input(
                "Search Review Text",
                placeholder="e.g., fit, stretch, small, return...",
                key="nlp_search_query",
            ).strip()
        with f4:
            st.write("")
            st.button("Reset", key="nlp_reset_btn", on_click=reset_nlp_filters_callback, width="stretch")

        c1, c2, c3 = st.columns(3)
        with c1:
            neutral_cut = st.slider("Neutral Term Filter Threshold", 0.30, 0.90, 0.65, 0.05, key="nlp_neu_cut")
        with c2:
            top_n_show = st.slider("Top N-Grams to Display", 5, 10, 8, key="nlp_top_n")
        with c3:
            k_topics = st.selectbox("LDA Topic Count (K)", options=[2, 3, 4, 5], index=1, key="nlp_k_topics")

    allowed_codes = []
    if "Recommended (1)" in rec_choices:
        allowed_codes.append(1)
    if "Not Recommended (0)" in rec_choices:
        allowed_codes.append(0)

    sub = df_reviews[
        df_reviews["recommended_ind"].isin(allowed_codes)
        & df_reviews["rating"].between(r_range[0], r_range[1])
    ].copy()

    if kw_search:
        sub = sub[sub["review_text"].astype(str).str.contains(kw_search, case=False, na=False, regex=False)]

    st.metric("Filtered Reviews Matching Criteria", f"{len(sub):,} / {len(df_reviews):,}")

    if len(sub) < 2:
        st.warning("Broaden your review filter or search query to compute n-grams and LDA topics.")
        return

    pos_ng, neg_ng, dropped_neutral = compute_ngrams_for_subset(sub, neutral_cut)

    g1, g2 = st.columns(2, gap="large")
    with g1:
        with st.container(border=True):
            st.subheader("Positive Distinctive N-Grams (Rec = 1)")
            p_sub = pos_ng[:top_n_show][::-1]
            fig_p, ax_p = plt.subplots(figsize=(6.8, 3.8))
            if p_sub:
                ax_p.barh([k for k, _ in p_sub], [v for _, v in p_sub], color="#2A9D8F")
            ax_p.set_xlabel("Differential Mean TF-IDF")
            ax_p.grid(axis="x", linestyle="--", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_p, width="stretch")

    with g2:
        with st.container(border=True):
            st.subheader("Negative Distinctive N-Grams (Rec = 0)")
            n_sub = neg_ng[:top_n_show][::-1]
            fig_n, ax_n = plt.subplots(figsize=(6.8, 3.8))
            if n_sub:
                ax_n.barh([k for k, _ in n_sub], [v for _, v in n_sub], color="#E63946")
            ax_n.set_xlabel("Differential Mean TF-IDF")
            ax_n.grid(axis="x", linestyle="--", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_n, width="stretch")

    with st.expander(f"Dynamically Filtered Neutral N-Grams ({len(dropped_neutral)} removed)"):
        st.write(", ".join(dropped_neutral[:30]) if dropped_neutral else "None at current threshold.")

    st.subheader(f"LDA Topic Clusters (K = {k_topics})")
    topics_df = fit_lda_for_subset(sub["review_text"].tolist(), k_topics)
    st.dataframe(topics_df, width="stretch", hide_index=True)


nlp_filtered_explorer(corpus_df)