import json
import re

import altair as alt
import pandas as pd
import requests
import streamlit as st

from customer_feedback import config

from customer_feedback.retrieval import (
    load_semantic_artifacts,
    load_embedding_model,
)

from customer_feedback.rag import answer_question


# Data loading


@st.cache_data
def load_serving_data():
    """
    Load analytical artifacts for the application.
    """

    with (config.serving_dir / "summary.json").open(
        "r", encoding="utf-8"
    ) as file:
        summary = json.load(file)

    products = pd.read_csv(
        config.serving_dir / "priority_products.csv",
        dtype={"parent_asin": str},
    )

    products = products.sort_values(
        ["low_rating_pct", "review_count", "parent_asin"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    monthly = pd.read_csv(
        config.serving_dir / "priority_product_monthly_metrics.csv",
        dtype={"parent_asin": str},
        parse_dates=["review_month"],
    )

    return summary, products, monthly


@st.cache_resource(scope="session")
def load_retrieval_resources():
    """
    Initialise semantic retrieval artifacts and the embedding model.
    """

    embeddings, chunks_df, manifest = load_semantic_artifacts(
        config.semantic_dir
    )

    model = load_embedding_model(manifest)

    return embeddings, chunks_df, model, manifest


# Overview


def render_overview(summary, products):
    """
    Display global indicators and priority products.
    """

    st.header("Overview")

    st.caption(
        "Amazon Reviews 2023 — Beauty and Personal Care"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Customer reviews",
        f"{summary['review_count']:,}",
    )

    col2.metric(
        "Reviewed products",
        f"{summary['product_count']:,}",
    )

    col3.metric(
        "Average rating",
        f"{summary['average_rating']:.2f} / 5",
    )

    col4.metric(
        "Low ratings",
        f"{summary['low_rating_pct']:.2f}%",
    )

    st.subheader("Rating distribution")

    middle_rating_count = (
        summary["review_count"]
        - summary["low_rating_count"]
        - summary["high_rating_count"]
    )

    distribution = pd.DataFrame({
        "Rating": ["1–2 stars", "3 stars", "4–5 stars"],
        "Reviews": [
            summary["low_rating_count"],
            middle_rating_count,
            summary["high_rating_count"],
        ],
    })

    distribution["Percentage"] = (
        100.0 * distribution["Reviews"]
        / summary["review_count"]
    )

    chart = (
        alt.Chart(distribution)
        .mark_bar(color="#527895")
        .encode(
            x=alt.X(
                "Rating:N",
                sort=["1–2 stars", "3 stars", "4–5 stars"],
                title=None,
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "Percentage:Q",
                title="Share of reviews (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            tooltip=[
                "Rating:N",
                alt.Tooltip("Reviews:Q", format=","),
                alt.Tooltip("Percentage:Q", format=".2f"),
            ],
        )
        .properties(height=280)
    )

    st.altair_chart(chart, width="stretch")

    st.subheader("Priority products")

    st.caption(
        f"Products with at least {summary['min_reviews']:,} reviews, "
        "ranked by the proportion of low ratings."
    )

    fields = [
        "parent_asin",
        "product_title",
        "review_count",
        "average_rating",
        "low_rating_pct",
    ]

    st.dataframe(
        products[fields],
        hide_index=True,
        width="stretch",
        column_config={
            "parent_asin": "Product ID",
            "product_title": "Product",
            "review_count": st.column_config.NumberColumn(
                "Reviews",
                format="%d",
            ),
            "average_rating": st.column_config.NumberColumn(
                "Average rating",
                format="%.2f",
            ),
            "low_rating_pct": st.column_config.NumberColumn(
                "Low ratings (%)",
                format="%.2f",
            ),
        },
    )


# Product analysis


def render_product_analysis(product, monthly):
    """
    Display product-level indicators and monthly trends.
    """

    st.header("Product Analysis")

    st.subheader(product["product_title"])

    st.caption(f"Product ID: {product['parent_asin']}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Reviews",
        f"{product['review_count']:,}",
    )

    col2.metric(
        "Average rating",
        f"{product['average_rating']:.2f} / 5",
    )

    col3.metric(
        "Low ratings",
        f"{product['low_rating_pct']:.2f}%",
    )

    col4.metric(
        "High ratings",
        f"{product['high_rating_pct']:.2f}%",
    )

    verified_pct = (
        100.0 * product["verified_purchase_count"]
        / product["review_count"]
    )

    text_pct = (
        100.0 * product["text_review_count"]
        / product["review_count"]
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Verified purchases",
        f"{verified_pct:.2f}%",
    )

    col2.metric(
        "Reviews with text",
        f"{text_pct:.2f}%",
    )

    history = monthly.loc[
        monthly["parent_asin"] == product["parent_asin"]
    ].copy()

    history = history.sort_values("review_month")

    history["average_rating"] = (
        history["rating_sum"] / history["review_count"]
    )

    history["low_rating_pct"] = (
        100.0 * history["low_rating_count"]
        / history["review_count"]
    )

    st.subheader("Monthly customer feedback")

    col1, col2 = st.columns(2)

    volume_chart = (
        alt.Chart(history)
        .mark_bar(color="#527895")
        .encode(
            x=alt.X("review_month:T", title=None),
            y=alt.Y("review_count:Q", title="Reviews"),
            tooltip=[
                alt.Tooltip(
                    "review_month:T",
                    title="Month",
                    format="%Y-%m",
                ),
                alt.Tooltip(
                    "review_count:Q",
                    title="Reviews",
                    format=",",
                ),
            ],
        )
        .properties(height=300)
    )

    rating_chart = (
        alt.Chart(history)
        .mark_line(color="#A45A52", point=True)
        .encode(
            x=alt.X("review_month:T", title=None),
            y=alt.Y(
                "low_rating_pct:Q",
                title="Low ratings (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            tooltip=[
                alt.Tooltip(
                    "review_month:T",
                    title="Month",
                    format="%Y-%m",
                ),
                alt.Tooltip(
                    "low_rating_pct:Q",
                    title="Low ratings (%)",
                    format=".2f",
                ),
                alt.Tooltip(
                    "review_count:Q",
                    title="Reviews",
                    format=",",
                ),
            ],
        )
        .properties(height=300)
    )

    with col1:
        st.markdown("**Review volume**")
        st.altair_chart(volume_chart, width="stretch")

    with col2:
        st.markdown("**Low-rating proportion**")
        st.altair_chart(rating_chart, width="stretch")

    st.caption(
        "Months without recorded reviews are omitted. "
        "Percentages based on small monthly review counts "
        "should be interpreted with caution."
    )


# Feedback assistant


def render_feedback_assistant(product, products):
    """
    Generate evidence-based answers to product-specific questions.
    """

    st.header("Feedback Assistant")

    parent_asin = product["parent_asin"]

    st.subheader(product["product_title"])

    st.caption(f"Product ID: {parent_asin}")

    with st.form(f"feedback_query_{parent_asin}"):

        query = st.text_area(
            "Question",
            placeholder=(
                "What problems do customers report about this product?"
            ),
            key=f"question_{parent_asin}",
            max_chars=500,
        )

        submitted = st.form_submit_button(
            "Analyse feedback",
            type="primary",
        )

    if submitted:

        st.session_state.pop("rag_result", None)

        if not query.strip():
            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Retrieving and analysing customer reviews..."):

                    embeddings, chunks_df, model, manifest = (
                        load_retrieval_resources()
                    )

                    if parent_asin not in manifest["product_ids"]:
                        raise ValueError(
                            "This product is not available in the semantic index."
                        )

                    token_count = len(
                        model.tokenizer(
                            query,
                            add_special_tokens=True,
                            truncation=False,
                        )["input_ids"]
                    )

                    if token_count > model.max_seq_length:
                        raise ValueError("The question exceeds the token limit.")

                    result = answer_question(
                        query=query,
                        parent_asin=parent_asin,
                        model=model,
                        embeddings=embeddings,
                        chunks_df=chunks_df,
                        ollama_url=config.ollama_url,
                        llm_name=config.llm_name,
                        options=config.generation_options,
                        top_k=config.top_k,
                        product_title=product["product_title"],
                        product_titles=products["product_title"].tolist(),
                    )

                st.session_state["rag_result"] = {
                    "parent_asin": parent_asin,
                    "query": query,
                    "result": result,
                }

            except (
                OSError,
                ValueError,
                RuntimeError,
                requests.RequestException,
            ) as error:

                st.error(f"Unable to generate a response: {error}")

    saved = st.session_state.get("rag_result")

    if saved is None or saved["parent_asin"] != parent_asin:
        return

    result = saved["result"]

    st.subheader("Analysis")

    st.caption(f"Question: {saved['query']}")

    if result["status"] == "supported":
        st.text(result["answer"])
        st.caption(
            "These excerpts come from the retrieved reviews. "
            "They cannot establish how common an issue is."
        )
    elif result["status"] == "invalid_response":
        st.warning(result["answer"])
    else:
        st.info(result["answer"])

    st.subheader("Retrieved evidence")

    for row in result["evidence"].itertuples(index=False):

        label = (
            f"[{row.source_id}] "
            f"Rating: {row.rating}/5 | "
            f"Similarity: {row.similarity:.3f}"
        )

        with st.expander(label):

            review_text = re.sub(
                r"<br\s*/?>",
                "\n",
                row.chunk_text,
                flags=re.IGNORECASE,
            )

            st.text(review_text)

            st.caption(f"Review ID: {row.review_id}")

            st.caption(
                f"Review date: {pd.Timestamp(row.review_timestamp).date()}"
            )

    with st.expander("Inference details"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieval",
            f"{result['retrieval_time']:.3f} s",
        )

        col2.metric(
            "Generation",
            f"{result['generation_time']:.2f} s",
        )

        total_time = (
            result["retrieval_time"]
            + result["generation_time"]
        )

        col3.metric(
            "Combined time",
            f"{total_time:.2f} s",
        )

        st.caption(f"Language model: {config.llm_name}")
        st.caption(f"Status: {result['status']}")
        st.caption(f"Completion reason: {result['completion_reason']}")
        if result["validation_error"]:
            st.caption(result["validation_error"])


# Application


def main():

    st.set_page_config(
        page_title="Customer Feedback Analytics",
        layout="wide",
    )

    st.title("Customer Feedback Analytics")

    try:

        summary, products, monthly = load_serving_data()

    except (OSError, ValueError) as error:

        st.error(f"Unable to load analytical artifacts: {error}")
        st.stop()

    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Product Analysis", "Feedback Assistant"],
    )

    if page == "Overview":

        render_overview(
            summary,
            products,
        )

    else:

        labels = {
            row.parent_asin: f"{row.parent_asin} — {row.product_title}"
            for row in products.itertuples(index=False)
        }

        parent_asin = st.sidebar.selectbox(
            "Select product",
            options=products["parent_asin"].tolist(),
            format_func=lambda value: labels[value],
        )

        product = products.loc[
            products["parent_asin"] == parent_asin
        ].iloc[0]

        if page == "Product Analysis":

            render_product_analysis(
                product,
                monthly,
            )

        else:

            render_feedback_assistant(product, products)


if __name__ == "__main__":
    main()

