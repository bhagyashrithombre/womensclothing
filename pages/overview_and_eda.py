from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.header("Interactive Visualizations")

@st.cache_data
def get_dataset_for_charts(session_df: pd.DataFrame | None) -> pd.DataFrame:
    if session_df is not None and len(session_df) > 0:
        df_c = session_df.copy()
    else:
        for p in [Path("womens_clothing.csv"), Path("data/womens_clothing.csv"), Path("../womens_clothing.csv")]:
            if p.exists():
                df_c = pd.read_csv(p)
                df_c.columns = [str(c).strip().lower().replace(" ", "_") for c in df_c.columns]
                break
        else:
            rng = np.random.default_rng(42)
            n = 1500
            rating = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.0373, 0.0660, 0.1187, 0.2160, 0.5620])
            prob_rec = np.where(rating >= 4, 0.958, np.where(rating == 3, 0.191, 0.145))
            df_c = pd.DataFrame(
                {
                    "clothing_id": rng.integers(100, 1200, size=n),
                    "age": rng.integers(18, 85, size=n),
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

    df_c["age"] = pd.to_numeric(df_c.get("age", 35), errors="coerce").fillna(35)
    df_c["rating"] = pd.to_numeric(df_c.get("rating", 4), errors="coerce").fillna(4)
    df_c["recommended_ind"] = pd.to_numeric(df_c.get("recommended_ind", 1), errors="coerce").fillna(1).astype(int)
    df_c["positive_feedback_count"] = (
        pd.to_numeric(df_c.get("positive_feedback_count", 0), errors="coerce").fillna(0).clip(lower=0)
    )
    if "department_name" not in df_c.columns:
        df_c["department_name"] = "General"
    if "division_name" not in df_c.columns:
        df_c["division_name"] = "All Divisions"
    df_c["recommendation_label"] = np.where(df_c["recommended_ind"] == 1, "Recommended (1)", "Not Recommended (0)")
    return df_c

df_viz = get_dataset_for_charts(st.session_state.get("active_df"))

with st.container(border=True):
    st.subheader("Chart Customization Controls")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        group_col = st.selectbox(
            "Group By Dimension",
            options=[col for col in ["department_name", "division_name", "rating"] if col in df_viz.columns],
        )
    with c2:
        metric_choice = st.selectbox(
            "Metric to Plot",
            options=["Recommendation Rate (%)", "Review Count", "Average Rating", "Avg Positive Feedback"],
        )
    with c3:
        plotly_style = st.selectbox(
            "Plotly Chart Type",
            options=["Bar Chart", "Horizontal Bar", "Bubble Summary"],
        )
    with c4:
        min_rating_filter = st.slider("Minimum Star Rating", min_value=1, max_value=5, value=1)

filtered_viz = df_viz[df_viz["rating"] >= min_rating_filter].copy()

agg_df = (
    filtered_viz.groupby(group_col, as_index=False)
    .agg(
        review_count=("rating", "count"),
        rec_rate_pct=("recommended_ind", lambda s: round(float(s.mean() * 100), 2)),
        avg_rating=("rating", lambda s: round(float(s.mean()), 2)),
        avg_feedback=("positive_feedback_count", lambda s: round(float(s.mean()), 2)),
        avg_age=("age", lambda s: round(float(s.mean()), 1)),
    )
)

metric_col_map = {
    "Recommendation Rate (%)": "rec_rate_pct",
    "Review Count": "review_count",
    "Average Rating": "avg_rating",
    "Avg Positive Feedback": "avg_feedback",
}
y_col = metric_col_map[metric_choice]
agg_df = agg_df.sort_values(y_col, ascending=False)

col_p, col_a = st.columns(2, gap="large")

with col_p:
    with st.container(border=True):
        st.subheader("Plotly Interactive Chart")
        hover_cols = {
            group_col: True,
            "review_count": True,
            "rec_rate_pct": ":.2f",
            "avg_rating": ":.2f",
            "avg_feedback": ":.2f",
            "avg_age": ":.1f",
        }

        if plotly_style == "Bar Chart":
            fig_px = px.bar(
                agg_df,
                x=group_col,
                y=y_col,
                color=group_col,
                hover_data=hover_cols,
                title=f"{metric_choice} by {group_col}",
                template="plotly_white",
            )
        elif plotly_style == "Horizontal Bar":
            fig_px = px.bar(
                agg_df.iloc[::-1],
                x=y_col,
                y=group_col,
                color=group_col,
                orientation="h",
                hover_data=hover_cols,
                title=f"{metric_choice} by {group_col}",
                template="plotly_white",
            )
        else:
            fig_px = px.scatter(
                agg_df,
                x="avg_rating",
                y="rec_rate_pct",
                size="review_count",
                color=group_col,
                hover_name=group_col,
                hover_data=hover_cols,
                size_max=42,
                title="Avg Rating vs. Recommendation Rate (Bubble = Review Volume)",
                template="plotly_white",
            )

        fig_px.update_layout(showlegend=False, margin=dict(l=10, r=10, t=45, b=10), height=410)
        st.plotly_chart(fig_px, width="stretch")

with col_a:
    with st.container(border=True):
        st.subheader("Altair Interactive Breakdown")
        alt_metric_choice = st.selectbox(
            "Altair Rating Breakdown Mode",
            options=["Stacked Review Counts", "Normalized Share (%)"],
            key="alt_mode_select",
        )

        stack_mode = "normalize" if alt_metric_choice == "Normalized Share (%)" else "zero"
        y_title = "Share of Reviews" if stack_mode == "normalize" else "Number of Reviews"

        alt_chart = (
            alt.Chart(filtered_viz)
            .mark_bar()
            .encode(
                x=alt.X("rating:O", title="Star Rating"),
                y=alt.Y("count():Q", stack=stack_mode, title=y_title),
                color=alt.Color(
                    "recommendation_label:N",
                    title="Recommendation",
                    scale=alt.Scale(
                        domain=["Recommended (1)", "Not Recommended (0)"],
                        range=["#2A9D8F", "#E63946"],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("rating:O", title="Star Rating"),
                    alt.Tooltip("recommendation_label:N", title="Status"),
                    alt.Tooltip("count():Q", title="Review Count"),
                    alt.Tooltip("mean(age):Q", title="Avg Age", format=".1f"),
                    alt.Tooltip("mean(positive_feedback_count):Q", title="Avg Feedback", format=".2f"),
                ],
            )
            .properties(height=365, title="Rating vs. Recommendation Status with Custom Tooltips")
            .interactive()
        )
        st.altair_chart(alt_chart, width="stretch")

st.subheader("Aggregated Summary Table")
st.dataframe(agg_df, width="stretch", hide_index=True)