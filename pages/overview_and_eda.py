from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.header("Dynamic Chart Filters")


@st.cache_data
def load_base_dataset(session_df: pd.DataFrame | None) -> pd.DataFrame:
    if session_df is not None and len(session_df) > 0:
        df = session_df.copy()
    else:
        for p in [
            Path("womens_clothing.csv"),
            Path("data/womens_clothing.csv"),
            Path("../womens_clothing.csv"),
        ]:
            if p.exists():
                df = pd.read_csv(p)
                df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
                break
        else:
            rng = np.random.default_rng(42)
            n = 1500
            rating = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.0373, 0.0660, 0.1187, 0.2160, 0.5620])
            prob_rec = np.where(rating >= 4, 0.958, np.where(rating == 3, 0.191, 0.145))
            df = pd.DataFrame(
                {
                    "clothing_id": rng.integers(100, 1200, size=n),
                    "age": rng.integers(18, 85, size=n),
                    "title": rng.choice(
                        ["Flattering cut", "Great quality", "Disappointed with fit", "True to size"],
                        size=n,
                    ),
                    "review_text": rng.choice(
                        [
                            "Fits true to size and fabric has great stretch.",
                            "Slightly looser around the bust, very comfortable.",
                            "Runs small in the bust, had to size up.",
                            "Great quality material and flattering silhouette.",
                        ],
                        size=n,
                    ),
                    "rating": rating,
                    "recommended_ind": rng.binomial(1, prob_rec),
                    "positive_feedback_count": rng.poisson(lam=2.5, size=n),
                    "division_name": rng.choice(["General", "General Petite", "Initmates"], size=n),
                    "department_name": rng.choice(
                        ["Dresses", "Bottoms", "Trend", "Tops", "Intimate", "Jackets"],
                        size=n,
                        p=[277 / 1500, 259 / 1500, 248 / 1500, 245 / 1500, 243 / 1500, 228 / 1500],
                    ),
                }
            )

    df["age"] = pd.to_numeric(df.get("age", 35), errors="coerce").fillna(35).astype(int)
    df["rating"] = pd.to_numeric(df.get("rating", 4), errors="coerce").fillna(4).astype(int)
    df["recommended_ind"] = pd.to_numeric(df.get("recommended_ind", 1), errors="coerce").fillna(1).astype(int)
    df["positive_feedback_count"] = (
        pd.to_numeric(df.get("positive_feedback_count", 0), errors="coerce").fillna(0).clip(lower=0).astype(int)
    )
    if "department_name" not in df.columns:
        df["department_name"] = "General"
    if "division_name" not in df.columns:
        df["division_name"] = "All Divisions"
    if "review_text" not in df.columns:
        df["review_text"] = ""
    if "title" not in df.columns:
        df["title"] = ""
    return df


base_df = load_base_dataset(st.session_state.get("active_df"))


@st.fragment
def interactive_filtered_charts(df_in: pd.DataFrame):
    with st.container(border=True):
        st.subheader("Multi-Select Dropdowns, Range Sliders & Search")

        # Row 1: Multi-select dropdowns + Search input
        ms1, ms2, srch = st.columns([1.1, 1.1, 1.2])
        with ms1:
            dept_options = sorted(df_in["department_name"].dropna().unique().tolist())
            selected_depts = st.multiselect(
                "Departments (Multi-Select)",
                options=dept_options,
                default=dept_options,
                key="frag_depts",
            )
        with ms2:
            div_options = sorted(df_in["division_name"].dropna().unique().tolist())
            selected_divs = st.multiselect(
                "Divisions (Multi-Select)",
                options=div_options,
                default=div_options,
                key="frag_divs",
            )
        with srch:
            search_term = st.text_input(
                "Search Reviews / Titles",
                placeholder="e.g., stretch, size, flattering...",
                key="frag_search",
            ).strip()

        # Row 2: Range sliders
        sl1, sl2, sl3 = st.columns(3)
        age_min, age_max = int(df_in["age"].min()), int(df_in["age"].max())
        fb_min, fb_max = int(df_in["positive_feedback_count"].min()), int(df_in["positive_feedback_count"].max())

        with sl1:
            if age_min < age_max:
                age_range = st.slider("Age Range", min_value=age_min, max_value=age_max, value=(age_min, age_max), key="frag_age")
            else:
                age_range = (age_min, age_max)
        with sl2:
            rating_range = st.slider("Star Rating Range", min_value=1, max_value=5, value=(1, 5), key="frag_rating")
        with sl3:
            if fb_min < fb_max:
                fb_range = st.slider(
                    "Positive Feedback Range", min_value=fb_min, max_value=fb_max, value=(fb_min, fb_max), key="frag_fb"
                )
            else:
                fb_range = (fb_min, fb_max)

    # Apply filters
    mask = (
        df_in["department_name"].isin(selected_depts)
        & df_in["division_name"].isin(selected_divs)
        & df_in["age"].between(age_range[0], age_range[1])
        & df_in["rating"].between(rating_range[0], rating_range[1])
        & df_in["positive_feedback_count"].between(fb_range[0], fb_range[1])
    )
    if search_term:
        text_hit = df_in["review_text"].astype(str).str.contains(search_term, case=False, na=False, regex=False) | df_in[
            "title"
        ].astype(str).str.contains(search_term, case=False, na=False, regex=False)
        mask = mask & text_hit

    sub = df_in[mask].copy()

    k1, k2, k3 = st.columns(3)
    k1.metric("Filtered Reviews", f"{len(sub):,} / {len(df_in):,}")
    k2.metric("Recommendation Rate", f"{sub['recommended_ind'].mean():.1%}" if len(sub) > 0 else "0.0%")
    k3.metric("Average Rating", f"{sub['rating'].mean():.2f}" if len(sub) > 0 else "0.00")

    if sub.empty:
        st.warning("No records match the current filter and search criteria.")
        return

    c_left, c_right = st.columns(2, gap="large")

    with c_left:
        with st.container(border=True):
            dept_agg = (
                sub.groupby("department_name", as_index=False)
                .agg(
                    reviews=("rating", "count"),
                    rec_rate=("recommended_ind", lambda s: round(float(s.mean() * 100), 1)),
                    avg_rating=("rating", lambda s: round(float(s.mean()), 2)),
                )
                .sort_values("reviews", ascending=False)
            )
            fig_px = px.bar(
                dept_agg,
                x="department_name",
                y="reviews",
                color="rec_rate",
                hover_data={"rec_rate": ":.1f", "avg_rating": ":.2f", "reviews": True},
                title="Reviews by Department (Color = Recommendation %)",
                template="plotly_white",
            )
            fig_px.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=370)
            st.plotly_chart(fig_px, width="stretch")

    with c_right:
        with st.container(border=True):
            sub["rec_status"] = np.where(sub["recommended_ind"] == 1, "Recommended (1)", "Not Recommended (0)")
            chart_alt = (
                alt.Chart(sub)
                .mark_bar()
                .encode(
                    x=alt.X("rating:O", title="Star Rating"),
                    y=alt.Y("count():Q", title="Review Count"),
                    color=alt.Color(
                        "rec_status:N",
                        title="Status",
                        scale=alt.Scale(
                            domain=["Recommended (1)", "Not Recommended (0)"],
                            range=["#2A9D8F", "#E63946"],
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip("rating:O", title="Rating"),
                        alt.Tooltip("rec_status:N", title="Status"),
                        alt.Tooltip("count():Q", title="Count"),
                        alt.Tooltip("mean(age):Q", title="Avg Age", format=".1f"),
                    ],
                )
                .properties(height=370, title="Star Rating Distribution by Recommendation")
                .interactive()
            )
            st.altair_chart(chart_alt, width="stretch")


interactive_filtered_charts(base_df)