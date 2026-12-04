from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="Women's Clothing",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1360px;
        }
        [data-testid="stMetric"] {
            background-color: rgba(29, 53, 87, 0.05);
            border: 1px solid rgba(29, 53, 87, 0.12);
            border-radius: 10px;
            padding: 12px 14px;
        }
        @media (max-width: 768px) {
            [data-testid="stHorizontalBlock"] {
                flex-direction: column !important;
                gap: 0.75rem !important;
            }
            [data-testid="column"] {
                width: 100% !important;
                flex: 1 1 100% !important;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).parent

page_definitions = [
    ("pages/overview_and_eda.py", "Overview & EDA", True),
    ("pages/model_benchmarks.py", "Model Benchmarks", False),
    ("pages/nlp_and_topics.py", "NLP & Topics", False),
    ("pages/live_scorer.py", "Live Predictor", False),
    ("pages/transformer_sentiment.py", "Transformer Sentiment", False)
]

pages = [
    st.Page(rel_path, title=title, default=is_default)
    for rel_path, title, is_default in page_definitions
    if (BASE_DIR / rel_path).exists()
]

pg = st.navigation(pages, position="sidebar")
pg.run()