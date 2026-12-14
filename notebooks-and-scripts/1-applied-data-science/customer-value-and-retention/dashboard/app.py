"""
Customer Value and Retention — Streamlit analytical demo.

This dashboard explores precomputed outputs from the portfolio notebooks.
It does not retrain models, run machine learning pipelines, or request files
from the user.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from auth_helpers import logout, protect_dashboard
from ui import load_css
from utils.charts import bar_chart
from utils.data_loader import (
    load_all_data, RFM_SNAPSHOT, SCORING_SNAPSHOT, CALIBRATION_YEARS
)
from utils.formatters import format_currency, format_number, format_percent, risk_level


st.set_page_config(
    page_title="Customer Value and Retention",
    layout="wide",
)

protect_dashboard()
load_css("assets/styles.css")


@st.cache_data(ttl=300, show_spinner=False)
def cached_data():
    """Cache validated CSV snapshots for five minutes between refreshes."""
    return load_all_data("CSV")


# -----------------------------------------------------------------------------
# Generic UI helpers
# -----------------------------------------------------------------------------

def render_header() -> None:
    st.markdown(
        """
        <div class="mic-header">
            <div class="mic-header-bar">
                <div>
                    <div class="mic-header-title">Customer Value and Retention</div>
                    <div class="portfolio-header-subtitle">
                        RFM Segmentation · Churn Risk · Customer Lifetime Value
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(cards: list[tuple[str, str, str]]) -> None:
    """Render KPI cards with native Streamlit containers.

    The previous version used one large HTML block. Some Streamlit versions can
    expose part of that block as raw text when the surrounding markdown changes.
    Native containers are more robust and keep the dashboard easier to maintain.
    """
    columns = st.columns(len(cards))
    for column, (label, value, subtitle) in zip(columns, cards):
        with column:
            with st.container(border=True):
                st.caption(label)
                st.markdown(f"### {value}")
                st.caption(subtitle)


def segment_counts(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("segment", as_index=False)
        .agg(customers=("customer_id", "nunique"))
        .sort_values("customers", ascending=False)
    )


def prepare_churn_data(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate an annualised historical-spend exposure proxy, not a forecast."""
    out = df.copy()
    out["risk_level"] = out["churn_probability"].apply(risk_level)
    out["annualised_spend"] = out["monetary"] / CALIBRATION_YEARS
    out["spend_exposure"] = out["annualised_spend"] * out["churn_probability"]
    return out


def show_dataframe(df: pd.DataFrame, columns: list[str] | None = None) -> None:
    table = df[columns] if columns else df
    st.dataframe(table, use_container_width=True, hide_index=True)


def render_business_note(title: str, body: str) -> None:
    st.info(f"**{title}** — {body}")



def render_interpretation(title: str, bullets: list[str]) -> None:
    """Render a concise explanation for technical and non-technical reviewers."""
    st.markdown(f"**{title}**")
    for bullet in bullets:
        st.markdown(f"- {bullet}")


def make_segment_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Create a segment-level business profile from RFM output."""
    profile = (
        df.groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "nunique"),
            recency=("recency", "mean"),
            frequency=("frequency", "mean"),
            monetary=("monetary", "mean"),
            total_monetary=("monetary", "sum"),
            avg_rfm_score=("rfm_normalized_score", "mean"),
        )
    )
    total_customers = profile["customers"].sum()
    total_revenue = profile["total_monetary"].sum()
    profile["customer_share"] = np.where(total_customers > 0, profile["customers"] / total_customers, 0)
    profile["revenue_share"] = np.where(total_revenue > 0, profile["total_monetary"] / total_revenue, 0)
    profile["avg_spend_per_order"] = profile["monetary"] / profile["frequency"].replace(0, np.nan)
    profile["recommended_action"] = profile["segment"].apply(add_strategy_recommendations)
    return profile


def add_churn_deciles(df: pd.DataFrame) -> pd.DataFrame:
    """Build a decile view for explaining model ranking power and business exposure."""
    out = df.copy()
    if len(out) == 0:
        return pd.DataFrame(columns=["risk_decile", "customers", "avg_churn_probability", "actual_churn_rate", "spend_exposure", "monetary"])
    ranked = out["churn_probability"].rank(method="first", ascending=False)
    bins = min(10, len(out))
    out["risk_decile"] = pd.qcut(ranked, q=bins, labels=[f"D{i}" for i in range(1, bins + 1)])
    deciles = (
        out.groupby("risk_decile", observed=True, as_index=False)
        .agg(
            customers=("customer_id", "nunique"),
            avg_churn_probability=("churn_probability", "mean"),
            actual_churn_rate=("churn", "mean"),
            spend_exposure=("spend_exposure", "sum"),
            monetary=("monetary", "sum"),
        )
    )
    deciles["risk_decile"] = deciles["risk_decile"].astype(str)
    return deciles


def add_clv_deciles(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise constructed value by rank within the selected population."""
    out = df.copy()
    ranked = out["constructed_clv"].rank(method="first", ascending=False)
    bins = min(10, len(out))
    out["clv_decile"] = pd.qcut(ranked, q=bins, labels=[f"D{i}" for i in range(1, bins + 1)])
    return (
        out.groupby("clv_decile", observed=True, as_index=False)
        .agg(customers=("customer_id", "nunique"),
             total_constructed_clv=("constructed_clv", "sum"))
    )


def add_strategy_recommendations(seg: str) -> str:
    """Map segment names to practical commercial recommendations."""
    name = str(seg)
    if name == "Champions":
        return "Maintain relationship; verify profitability before incentives"
    if name == "High Value but Cooling":
        return "Assess reactivation potential and profitability"
    if name == "Frequent Low-Spend Customers":
        return "Test cross-sell or bundles subject to margin"
    if name == "Declining Frequent Buyers":
        return "Investigate reduced purchase frequency"
    if "Recent Low-Value" in name or "Active Minimal" in name:
        return "Nurture through low-cost lifecycle campaigns"
    if "Lost" in name or "Inactive" in name:
        return "Reactivate selectively only when value justifies cost"
    return "Monitor and test lightweight campaigns"


def classify_retention_action(probability: float, exposure: float, exposure_q75: float) -> str:
    """Translate churn probability and value exposure into an action tier."""
    if probability >= 0.70 and exposure >= exposure_q75:
        return "High-risk review"
    if probability >= 0.70:
        return "Low-cost retention review"
    if probability >= 0.40 and exposure >= exposure_q75:
        return "Value watchlist"
    return "Monitor"


def classify_value_action(clv: float, churn_probability: float, clv_q75: float) -> str:
    """Screen potential actions using economic value and individual churn risk."""
    if clv <= 0:
        return "Review profitability"
    if clv >= clv_q75 and churn_probability >= 0.40:
        return "Retention candidates"
    if clv >= clv_q75:
        return "Maintain high value"
    if churn_probability >= 0.40:
        return "Low-cost retention review"
    return "Standard lifecycle"


# <><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><>
# Load data
# <><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><>

render_header()
with st.sidebar:
    st.header("Analytical snapshots")
    st.caption("RFM: 30 June 2025 · Churn and CLV: 30 June 2024")
    if st.button("Refresh data"):
        cached_data.clear()
    if st.button("Sign Out", key="sidebar_logout"):
        logout()
        st.rerun()

try:
    with st.spinner("Loading analytical snapshots..."):
        segmentation_df, churn_raw_df, clv_df = cached_data()
except (ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()

churn_df = prepare_churn_data(churn_raw_df)
exposure_q75 = churn_df["spend_exposure"].quantile(0.75)
clv_q75 = clv_df.loc[clv_df["constructed_clv"] > 0, "constructed_clv"].quantile(0.75)
if pd.isna(clv_q75):
    clv_q75 = float("inf")

st.caption("Precomputed analytical results · Historical demonstration")
st.markdown("### Executive Snapshot")
render_kpi_cards([
    ("Customer Base", format_number(len(segmentation_df)), "RFM · 30 Jun 2025"),
    ("Scored Customers", format_number(len(churn_df)), "Churn and CLV · 30 Jun 2024"),
    ("Mean Churn Probability", format_percent(churn_df["churn_probability"].mean()), "Scoring cohort · one-year risk"),
    ("Total Constructed CLV", format_currency(clv_df["constructed_clv"].sum()), "Scoring cohort · scenario valuation"),
])
render_business_note(
    "Analytical scope",
    "RFM describes the full historical customer base as at 30 June 2025. Churn and CLV refer to the earlier 30 June 2024 cohort; churn outcomes are observed over the following year. The two snapshots are not combined into a single customer ranking."
)
seg_tab, churn_tab, clv_tab = st.tabs(
    ["Customer Segmentation", "Churn Prediction", "Customer Lifetime Value"]
)


# -----------------------------------------------------------------------------
# Tab 1 — Customer Segmentation
# -----------------------------------------------------------------------------

with seg_tab:
    st.subheader("Customer Segmentation")
    st.caption(f"Snapshot: {RFM_SNAPSHOT} · Historical purchasing behaviour, not profitability.")

    st.markdown("### Filters")
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        selected_segments = st.multiselect(
            "Segment", options=sorted(segmentation_df["segment"].unique()),
            default=sorted(segmentation_df["segment"].unique()),
            key="segmentation_segment_filter",
        )
    with filter_col2:
        score_range = st.slider("Normalised RFM score", 0.0, 1.0, (0.0, 1.0))
    seg_filtered = segmentation_df[
        segmentation_df["segment"].isin(selected_segments)
        & segmentation_df["rfm_normalized_score"].between(*score_range)
    ]

    if seg_filtered.empty:
        st.info("No customers match the selected filters.")
    else:
        render_kpi_cards(
            [
                ("Customers", format_number(seg_filtered["customer_id"].nunique()), "Filtered customer base"),
                ("Behavioural Segments", format_number(seg_filtered["segment"].nunique()), "Displayed customer groups"),
                ("Avg. Orders", format_number(seg_filtered["frequency"].mean(), 2), "Orders per customer"),
                ("Avg. Historical Spend", format_currency(seg_filtered["monetary"].mean()), "Revenue per customer"),
            ]
        )

        render_business_note(
            "How to read this view",
            "Use the segments to identify behavioural differences and potential commercial actions. Spending is not profit; check margins and intervention costs before committing resources. Scores indicate relative behavioural ranking, not economic value."
        )

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            counts = segment_counts(seg_filtered)
            st.plotly_chart(
                bar_chart(
                    counts,
                    x="segment",
                    y="customers",
                    title="Customer Distribution by Segment",
                    labels={"segment": "Segment", "customers": "Customers"},
                ),
                use_container_width=True,
            )

        with col2:
            rfm_profile = make_segment_profile(seg_filtered).sort_values("monetary", ascending=False)
            st.plotly_chart(
                bar_chart(
                    rfm_profile,
                    x="segment",
                    y="monetary",
                    title="Average Historical Spend by Segment",
                    labels={"segment": "Segment", "monetary": "Average monetary value"},
                ),
                use_container_width=True,
            )

        st.markdown("### Segment Playbook")
        playbook = rfm_profile.merge(counts, on="segment", suffixes=("", "_count"))
        playbook["priority"] = np.select(
            [
                playbook["segment"].eq("Champions"),
                playbook["segment"].eq("High Value but Cooling"),
                playbook["segment"].str.contains("Lost|Inactive", case=False, regex=True),
            ],
            ["Relationship review", "Win back review", "Selective reactivation"],
            default="Grow efficiently",
        )
        playbook["suggested_action"] = np.select(
            [
                playbook["priority"].eq("Relationship review"),
                playbook["priority"].eq("Win back review"),
                playbook["priority"].eq("Selective reactivation"),
            ],
            [
                "Maintain service quality; verify profitability before incentives",
                "Assess reactivation potential and margin",
                "Low-cost campaigns only when expected value justifies the spend",
            ],
            default="Test low-cost cross-sell or frequency-building campaigns",
        )
        show_dataframe(
            playbook[["segment", "priority", "suggested_action", "customers", "recency", "frequency", "monetary"]]
            .sort_values(["priority", "monetary"], ascending=[True, False])
        )

        st.markdown("### Segment Strategy Matrix")
        st.caption(
            "Each point is a segment, positioned by recency and average historical spend, "
            "with bubble size showing how many customers are affected."
        )
        strategy_matrix = rfm_profile.copy()
        strategy_matrix["recommended_action"] = strategy_matrix["segment"].apply(add_strategy_recommendations)
        fig_strategy = px.scatter(
            strategy_matrix,
            x="recency",
            y="monetary",
            size="customers",
            color="segment",
            hover_data=["frequency", "customers", "avg_spend_per_order", "recommended_action"],
            title="Segment Strategy Matrix: Recency vs Spend",
            labels={
                "recency": "Average days since last purchase",
                "monetary": "Average historical spend",
                "customers": "Customers",
                "frequency": "Average orders",
                "avg_spend_per_order": "Average spend per order",
                "recommended_action": "Recommended action",
            },
            template="plotly_white",
        )
        fig_strategy.add_vline(x=strategy_matrix["recency"].median(), line_dash="dash", opacity=0.35)
        fig_strategy.add_hline(y=strategy_matrix["monetary"].median(), line_dash="dash", opacity=0.35)
        fig_strategy.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
        st.plotly_chart(fig_strategy, use_container_width=True)

        render_interpretation(
            "Interpreting the segment matrix",
            [
                "Recency indicates how recently customers purchased.",
                "Average spend and purchase frequency describe behaviour rather than profitability.",
                "Dashed lines are medians of the displayed segment averages, not validated decision thresholds.",
            ],
        )

        st.markdown("### Business Composition Views")
        comp_col1, comp_col2 = st.columns(2)
        with comp_col1:
            revenue_share = rfm_profile.sort_values("revenue_share", ascending=False)
            fig_revenue_share = px.bar(
                revenue_share,
                x="revenue_share",
                y="segment",
                orientation="h",
                title="Revenue Concentration by Segment",
                labels={"revenue_share": "Share of historical revenue", "segment": "Segment"},
                template="plotly_white",
            )
            fig_revenue_share.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10), yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_revenue_share, use_container_width=True)

        with comp_col2:
            fig_tree = px.treemap(
                rfm_profile,
                path=["segment"],
                values="customers",
                color="monetary",
                title="Customer Base Size with Average Value",
                labels={"customers": "Customers", "monetary": "Average historical spend"},
                template="plotly_white",
            )
            fig_tree.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig_tree, use_container_width=True)

        score_col1, score_col2 = st.columns(2)
        with score_col1:
            fig_rfm_box = px.box(
                seg_filtered,
                x="segment",
                y="rfm_normalized_score",
                title="RFM Score Spread by Segment",
                labels={"segment": "Segment", "rfm_normalized_score": "Normalised RFM score"},
                template="plotly_white",
            )
            fig_rfm_box.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10), xaxis_tickangle=-35)
            st.plotly_chart(fig_rfm_box, use_container_width=True)

        with score_col2:
            fig_freq_value = px.scatter(
                rfm_profile,
                x="frequency",
                y="monetary",
                size="customers",
                color="segment",
                hover_data=["recency", "revenue_share", "recommended_action"],
                title="Frequency vs Value by Segment",
                labels={"frequency": "Average orders", "monetary": "Average historical spend", "customers": "Customers"},
                template="plotly_white",
            )
            fig_freq_value.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig_freq_value, use_container_width=True)

        st.markdown("### Filtered Customer Table")
        show_dataframe(
            seg_filtered.sort_values("rfm_normalized_score", ascending=False),
            columns=[
                "customer_id",
                "segment",
                "recency",
                "frequency",
                "monetary",
                "rfm_normalized_score",
                "cluster",
            ],
        )


# -----------------------------------------------------------------------------
# Tab 2 — Churn Prediction
# -----------------------------------------------------------------------------

with churn_tab:
    st.subheader("Churn Prediction")
    st.caption(f"Snapshot: {SCORING_SNAPSHOT} · Validation: 30 June 2024 to 29 June 2025 · Retrospective out-of-sample scores.")

    st.markdown("### Filters")
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        churn_segments = st.multiselect(
            "Segment",
            options=sorted(churn_df["segment"].dropna().unique()),
            default=sorted(churn_df["segment"].dropna().unique()),
            key="churn_segment_filter",
        )
    with filter_col2:
        risk_levels = st.multiselect(
            "Risk level",
            options=["Low", "Medium", "High"],
            default=["Low", "Medium", "High"],
            key="churn_risk_level_filter",
        )

    churn_filtered = churn_df[
        churn_df["segment"].isin(churn_segments) & churn_df["risk_level"].isin(risk_levels)
    ]


    if churn_filtered.empty:
        st.info("No customers match the selected filters.")
    else:
        render_kpi_cards(
            [
                ("Customers", format_number(churn_filtered["customer_id"].nunique()), "Filtered scoring base"),
                ("Avg. Churn Risk", format_percent(churn_filtered["churn_probability"].mean()), "Mean predicted probability"),
                ("Observed Churn", format_percent(churn_filtered["churn"].mean()), "No purchase in validation year"),
                ("Spend Exposure", format_currency(churn_filtered["spend_exposure"].sum(), 0), "Historical spend × risk proxy"),
            ]
        )

        render_business_note(
            "Retention lens",
            "Spend exposure equals historical spend annualised over the full calibration window, multiplied by the estimated one-year churn probability. It is a prioritisation proxy, not a forecast of lost revenue or incremental campaign benefit. Risk bands (40% and 70%) and the cohort exposure quartile are illustrative thresholds."
        )

        st.divider()
        churn_filtered = churn_filtered.copy()
        churn_filtered["retention_action"] = churn_filtered.apply(
            lambda row: classify_retention_action(
                row["churn_probability"], row["spend_exposure"], exposure_q75
            ),
            axis=1,
        )

        churn_by_segment = (
            churn_filtered.groupby("segment", as_index=False)
            .agg(
                customers=("customer_id", "nunique"),
                avg_churn_probability=("churn_probability", "mean"),
                spend_exposure=("spend_exposure", "sum"),
                avg_monetary=("monetary", "mean"),
            )
            .sort_values("spend_exposure", ascending=False)
        )

        col1, col2 = st.columns(2)

        with col1:
            fig_churn_matrix = px.scatter(
                churn_by_segment,
                x="avg_churn_probability",
                y="spend_exposure",
                size="customers",
                color="segment",
                hover_data=["avg_monetary", "customers"],
                title="Retention Priority Matrix: Risk vs Commercial Exposure",
                labels={
                    "avg_churn_probability": "Average churn probability",
                    "spend_exposure": "Annualised spend × churn probability",
                    "avg_monetary": "Average historical spend",
                    "customers": "Customers",
                },
                template="plotly_white",
            )
            fig_churn_matrix.add_vline(x=churn_by_segment["avg_churn_probability"].median(), line_dash="dash", opacity=0.35)
            fig_churn_matrix.add_hline(y=churn_by_segment["spend_exposure"].median(), line_dash="dash", opacity=0.35)
            fig_churn_matrix.update_xaxes(tickformat=".0%", range=[0, 1])
            fig_churn_matrix.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig_churn_matrix, use_container_width=True)

        with col2:
            action_summary = (
                churn_filtered.groupby("retention_action", as_index=False)
                .agg(
                    customers=("customer_id", "nunique"),
                    spend_exposure=("spend_exposure", "sum"),
                    avg_churn_probability=("churn_probability", "mean"),
                )
                .sort_values("spend_exposure", ascending=False)
            )
            st.plotly_chart(
                bar_chart(
                    action_summary,
                    x="retention_action",
                    y="spend_exposure",
                    title="Spend Exposure by Review Tier",
                    labels={
                        "retention_action": "Action tier",
                        "spend_exposure": "Annualised spend × churn probability",
                    },
                ),
                use_container_width=True,
            )

        st.markdown("### Model-to-Business Diagnostics")
        st.caption("Rank groups are recalculated for the selected customers (D1 = highest risk); the plot mixes out-of-fold and held-out scores and is descriptive, not a new independent model test.")
        deciles = add_churn_deciles(churn_filtered)
        diag_col1, diag_col2 = st.columns(2)
        with diag_col1:
            fig_lift = px.line(
                deciles,
                x="risk_decile",
                y=["avg_churn_probability", "actual_churn_rate"],
                markers=True,
                title="Risk Deciles: Predicted vs Observed Churn",
                labels={"risk_decile": "Predicted risk decile", "value": "Churn rate", "variable": "Metric"},
                template="plotly_white",
            )
            fig_lift.update_yaxes(tickformat=".0%", range=[0, 1])
            fig_lift.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig_lift, use_container_width=True)

        with diag_col2:
            fig_decile_exposure = px.bar(
                deciles,
                x="risk_decile",
                y="spend_exposure",
                title="Spend Exposure by Risk Decile",
                labels={"risk_decile": "Predicted risk decile", "spend_exposure": "Annualised spend × churn probability"},
                template="plotly_white",
            )
            fig_decile_exposure.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig_decile_exposure, use_container_width=True)

        render_interpretation(
            "Interpreting churn risk",
            [
                "The calibrated probability describes the risk of no purchase during the validation year.",
                "Risk groups compare mean estimated probability with the observed inactivity rate.",
                "Spend exposure is a screening proxy; profitability and intervention costs must be assessed separately.",
            ],
        )

        exposure_col1, exposure_col2 = st.columns(2)
        with exposure_col1:
            top_exposed_segments = churn_by_segment.sort_values("spend_exposure", ascending=True)
            fig_segment_exposure = px.bar(
                top_exposed_segments,
                x="spend_exposure",
                y="segment",
                orientation="h",
                title="Spend Exposure by Segment",
                labels={"spend_exposure": "Annualised spend × churn probability", "segment": "Segment"},
                template="plotly_white",
            )
            fig_segment_exposure.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig_segment_exposure, use_container_width=True)

        with exposure_col2:
            fig_action_customers = px.bar(
                action_summary.sort_values("customers", ascending=False),
                x="retention_action",
                y="customers",
                title="Retention Workload by Customer Count",
                labels={"retention_action": "Action tier", "customers": "Customers"},
                template="plotly_white",
            )
            fig_action_customers.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10), xaxis_tickangle=-20)
            st.plotly_chart(fig_action_customers, use_container_width=True)

        st.markdown("### Segment Retention Plan")
        segment_retention_plan = churn_by_segment.copy()
        segment_retention_plan["recommended_action"] = np.select(
            [
                segment_retention_plan["spend_exposure"] >= segment_retention_plan["spend_exposure"].quantile(0.75),
                segment_retention_plan["avg_churn_probability"] >= 0.70,
                segment_retention_plan["avg_churn_probability"] >= 0.40,
            ],
            [
                "Review high spend exposure and margin",
                "Assess low-cost retention options",
                "Monitor and test low-cost nudges",
            ],
            default="Keep in standard lifecycle programme",
        )
        show_dataframe(
            segment_retention_plan[[
                "segment",
                "customers",
                "avg_churn_probability",
                "spend_exposure",
                "avg_monetary",
                "recommended_action",
            ]]
        )

        st.markdown("### Retention Priority Queue")
        priority_queue = churn_filtered.sort_values("spend_exposure", ascending=False).head(25)
        show_dataframe(
            priority_queue,
            columns=[
                "customer_id",
                "segment",
                "risk_level",
                "retention_action",
                "churn_probability",
                "monetary",
                "annualised_spend",
                "spend_exposure",
                "recency",
                "frequency",
                "rfm_normalized_score",
            ],
        )

        st.markdown("### Filtered Churn Table")
        show_dataframe(
            churn_filtered.sort_values("churn_probability", ascending=False),
            columns=[
                "customer_id",
                "segment",
                "risk_level",
                "retention_action",
                "churn_probability",
                "churn_prediction",
                "churn",
                "prediction_source",
                "recency",
                "frequency",
                "monetary",
                "annualised_spend",
                "spend_exposure",
            ],
        )


# -----------------------------------------------------------------------------
# Tab 3 — Customer Lifetime Value
# -----------------------------------------------------------------------------

with clv_tab:
    st.subheader("Customer Lifetime Value")
    st.caption(f"Snapshot: {SCORING_SNAPSHOT} · Scenario-based economic valuation, not observed future profit.")
    st.markdown("### Filters")
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        clv_segments = st.multiselect(
            "Segment", options=sorted(clv_df["segment"].unique()),
            default=sorted(clv_df["segment"].unique()), key="clv_segment_filter"
        )
    with filter_col2:
        value_sign = st.multiselect(
            "Economic value", ["Positive", "Zero", "Negative"],
            default=["Positive", "Zero", "Negative"], key="clv_sign"
        )
    clv_filtered = clv_df.copy()
    clv_filtered["value_sign"] = np.select(
        [clv_filtered["constructed_clv"] > 0, clv_filtered["constructed_clv"] < 0],
        ["Positive", "Negative"], default="Zero"
    )
    clv_filtered = clv_filtered[
        clv_filtered["segment"].isin(clv_segments)
        & clv_filtered["value_sign"].isin(value_sign)
    ].copy()

    if clv_filtered.empty:
        st.info("No customers match the selected filters.")
    else:
        render_kpi_cards([
            ("Customers", format_number(len(clv_filtered)), "Filtered scoring cohort"),
            ("Total Constructed CLV", format_currency(clv_filtered["constructed_clv"].sum()), "Discounted scenario value"),
            ("Avg. Annual Profit", format_currency(clv_filtered["annual_profit"].mean()), "Historical gross profit proxy"),
            ("Negative CLV", format_number((clv_filtered["constructed_clv"] < 0).sum()), "Customers requiring review"),
        ])
        render_business_note(
            "Investment lens",
            "Constructed CLV already incorporates individual churn probability and segment discount rate. No second churn adjustment is applied. Negative valuations are retained. The valuation depends on standard costs, constant profitability and retention, and heuristic discount rates."
        )
        st.divider()
        clv_filtered["value_action"] = clv_filtered.apply(
            lambda row: classify_value_action(row["constructed_clv"], row["churn_probability"], clv_q75), axis=1
        )
        clv_by_segment = (
            clv_filtered.groupby("segment", as_index=False)
            .agg(customers=("customer_id", "nunique"),
                 avg_constructed_clv=("constructed_clv", "mean"),
                 total_constructed_clv=("constructed_clv", "sum"),
                 avg_churn_probability=("churn_probability", "mean"),
                 total_annual_profit=("annual_profit", "sum"),
                 discount_rate=("segment_discount_rate", "mean"))
            .sort_values("total_constructed_clv", ascending=False)
        )
        col1, col2 = st.columns(2)
        with col1:
            fig = px.scatter(
                clv_by_segment, x="avg_churn_probability", y="avg_constructed_clv",
                size="customers", color="segment",
                hover_data=["total_constructed_clv", "total_annual_profit", "customers"],
                title="Value Investment Matrix: CLV vs Churn Risk",
                labels={"avg_churn_probability": "Mean individual churn probability",
                        "avg_constructed_clv": "Average constructed CLV"}, template="plotly_white"
            )
            fig.add_vline(x=0.40, line_dash="dash", opacity=0.4)
            fig.add_hline(y=0, line_dash="dash", opacity=0.4)
            fig.update_xaxes(tickformat=".0%", range=[0, 1])
            fig.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            action_summary = (
                clv_filtered.groupby("value_action", as_index=False)
                .agg(customers=("customer_id", "nunique"),
                     total_constructed_clv=("constructed_clv", "sum"))
                .sort_values("total_constructed_clv", ascending=False)
            )
            st.plotly_chart(bar_chart(action_summary, x="value_action", y="total_constructed_clv",
                title="Constructed CLV by Review Tier",
                labels={"value_action": "Illustrative review tier", "total_constructed_clv": "Total constructed CLV"}),
                use_container_width=True)
        st.caption("Review tiers use the full cohort's 75th percentile of positive CLV and a 40% churn threshold. These are screening rules, not optimised campaign policies.")

        st.markdown("### Value Concentration")
        deciles = add_clv_deciles(clv_filtered)
        value_col1, value_col2 = st.columns(2)
        with value_col1:
            st.plotly_chart(bar_chart(deciles, x="clv_decile", y="total_constructed_clv",
                title="Constructed CLV by Value Decile",
                labels={"clv_decile": "Rank group (D1 = highest CLV)", "total_constructed_clv": "Total constructed CLV"}),
                use_container_width=True)
        with value_col2:
            fig = px.bar(clv_by_segment.sort_values("total_constructed_clv"),
                x="total_constructed_clv", y="segment", orientation="h",
                title="Total Constructed CLV by Segment",
                labels={"total_constructed_clv": "Total constructed CLV", "segment": "Segment"}, template="plotly_white")
            fig.add_vline(x=0, line_dash="dash", opacity=0.4)
            fig.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Rank groups are recalculated within the selected population. Negative values reduce total economic value.")

        dist_col1, dist_col2 = st.columns(2)
        with dist_col1:
            fig = px.box(clv_filtered, x="segment", y="constructed_clv",
                title="Constructed CLV Distribution by Segment", template="plotly_white",
                labels={"constructed_clv": "Constructed CLV", "segment": "Segment"})
            fig.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10), xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)
        with dist_col2:
            fig = px.scatter(clv_filtered, x="annual_profit", y="constructed_clv", color="segment",
                hover_data=["customer_id", "churn_probability", "segment_discount_rate"],
                title="Annualised Profit vs Constructed CLV", template="plotly_white",
                labels={"annual_profit": "Annualised historical profit", "constructed_clv": "Constructed CLV"})
            fig.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Segment Value Profile")
        show_dataframe(clv_by_segment.round(4))
        st.markdown("### Customer CLV Ranking")
        show_dataframe(clv_filtered.sort_values("constructed_clv", ascending=False).head(50), columns=[
            "customer_id", "segment", "value_action", "annual_profit", "churn_probability",
            "segment_discount_rate", "constructed_clv"
        ])
        st.markdown("### Filtered CLV Table")
        show_dataframe(clv_filtered.sort_values("constructed_clv", ascending=False), columns=[
            "customer_id", "segment", "value_action", "customer_profit", "annual_profit",
            "churn_probability", "segment_discount_rate", "constructed_clv"
        ])

    with st.expander("Regression experiment — model assessment"):
        st.caption("The regression approximates a directly calculable valuation, not realised future profit. Its predictions are not used for prioritisation. Metrics below refer to the full held-out test population, independent of the display filters.")
        test = clv_df[clv_df["prediction_source"].eq("Held-Out Test")]
        if test.empty:
            st.info("No held-out regression scores are available.")
        else:
            errors = test["constructed_clv"] - test["predicted_clv"]
            sse = (errors ** 2).sum()
            sst = ((test["constructed_clv"] - test["constructed_clv"].mean()) ** 2).sum()
            render_kpi_cards([
                ("Test Customers", format_number(len(test)), "Held-out population"),
                ("RMSE", format_number(np.sqrt((errors ** 2).mean()), 2), "Approximation error"),
                ("MAE", format_number(errors.abs().mean(), 2), "Absolute error"),
                ("R²", format_number(1 - sse / sst if sst > 0 else np.nan, 4), "Constructed target"),
            ])
            fig = px.scatter(test, x="constructed_clv", y="predicted_clv", color="segment",
                hover_data=["customer_id", "residual"], title="Predicted versus Constructed CLV (Held-Out Test)",
                template="plotly_white")
            lo = test[["constructed_clv", "predicted_clv"]].min().min()
            hi = test[["constructed_clv", "predicted_clv"]].max().max()
            fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="grey"))
            fig.update_yaxes(scaleanchor="x", scaleratio=1)
            fig.update_layout(title_x=0.02, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig, use_container_width=True)
