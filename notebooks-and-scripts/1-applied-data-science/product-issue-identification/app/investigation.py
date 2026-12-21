"""Streamlit view for independent, evidence-backed review questions."""

from time import perf_counter

import re

import httpx
import streamlit as st
from ollama import ResponseError

from agent.graph import MODEL, build_graph

def format_ranking(answer):
    """Allow bold labels while escaping other Markdown in model output."""
    escaped = re.sub(r"([\\`_{}\[\]()<>#+!|~$])", r"\\\1", answer)
    return escaped.replace("\n", "  \n")


EXAMPLES = {
    "Find a customer quote": (
        "Which topic has the highest negative share? "
        "Give its review count and one customer quote from that topic."
    ),
    "Compare two topics": (
        "Compare poor value for money and limited durability "
        "in terms of review volume and negative share."
    ),
    "Check review volume": (
        "How many reviews were assigned to limited durability or staying power?"
    ),
}


@st.cache_resource(show_spinner=False)
def load_graph():
    """Share the compiled graph. Each invocation starts with an empty state."""
    return build_graph()


def display_result(item):
    """Display the response alongside its source rows and routing decisions."""
    with st.chat_message("user"):
        st.text(item["question"])
    with st.chat_message("assistant"):
        if item["status"] == "answered":
            if (item["evidence"] and "**" in item["answer"]
                    and all(row["name"] == "rank_issues" for row in item["evidence"])):
                st.markdown(format_ranking(item["answer"]))
            else:
                st.text(item["answer"])
        else:
            st.warning(item["answer"])
        count = sum(step["step"] == "model" for step in item["trace"])
        route = f"{count} model call{'s' if count != 1 else ''}" if count else "Rule only"
        elapsed = item["elapsed"]
        duration = f"{elapsed:.2f} s" if elapsed >= 1 else f"{elapsed * 1000:.1f} ms"
        st.caption(f"{duration} · {route} · {item['status']}")
        if item["evidence"]:
            with st.expander("View evidence"):
                for row in item["evidence"]:
                    name, data = row["name"], row["result"]
                    titles = {
                        "rank_issues": "Topic ranking",
                        "compare_issues": "Topic comparison",
                        "get_issue_statistics": "Topic statistics",
                        "get_representative_reviews": "Customer reviews",
                        "predict_sentiment": "Sentiment prediction",
                    }
                    st.markdown(f"**{titles.get(name, name)}**")
                    if name == "predict_sentiment":
                        st.caption("Source · Sentiment API")
                        st.json(data)
                    elif name == "get_representative_reviews":
                        st.caption("representative-topic-reviews.csv · " + row["args"]["topic_label"])
                        for review in data:
                            st.caption(f"Rating · {review['rating']} / 5")
                            st.text(review["analysis_text"])
                    else:
                        st.caption("Source · topic-summary.csv")
                        rows = data if isinstance(data, list) else [data]
                        st.dataframe(
                            [{"Topic": r["topic_label"],
                              "Reviews": r["reviews"],
                              "Parent products": r["products"],
                              "One or two stars": 100 * r["negative_share"],
                              "Actionability": r["actionability"].title()}
                             for r in rows],
                            hide_index=True, use_container_width=True,
                            column_config={"One or two stars": st.column_config.NumberColumn(
                                format="%.2f%%")},
                        )
        with st.expander("Execution details"):
            if count:
                st.text(f"Configured model · {MODEL}")
            st.json(item["trace"])


def investigate():
    """Run a question and retain up to five results in this session."""
    st.header("Investigation Assistant")
    st.caption("Ask in English about one- to three-star reviews or classify a new review. "
               "Each question starts a separate investigation.")
    st.write("Negative share is the proportion of one- or two-star reviews within a topic. "
             "These figures cannot establish product failure rates.")
    history = st.session_state.setdefault("investigations", [])
    if st.sidebar.button("Clear history"):
        history.clear()
    question = None
    for column, (label, example) in zip(st.columns(3), EXAMPLES.items()):
        if column.button(label, help=example, use_container_width=True):
            question = example
    prompt = st.chat_input("Ask about product issues or paste a review to classify", max_chars=3000)
    question = (prompt or question or "").strip()
    if question:
        try:
            with st.spinner("Checking the evidence…"):
                graph = load_graph()
                started = perf_counter()
                state = graph.invoke({"question": question})
                item = {key: state[key] for key in ("answer", "status", "trace", "evidence")}
                item.update(question=question, elapsed=perf_counter() - started)
                history.append(item)
                del history[:-5]
        except (httpx.HTTPError, ConnectionError, ResponseError, TimeoutError):
            st.error(f"Cannot reach the configured model. Check Ollama, the host address and {MODEL}.")
        except ValueError:
            st.error("Check the notebook exports and the model response.")
    for item in history:
        display_result(item)
