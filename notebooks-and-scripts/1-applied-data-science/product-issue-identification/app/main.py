"""Local dashboard for the All_Beauty review analysis."""

import os
from time import perf_counter

import requests
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "notebooks" / "output" / "tables"
API_URL = os.getenv("SENTIMENT_API_URL", "http://127.0.0.1:7071/api").rstrip("/")

COLOURS = {"Negative": "#b44e32", "Neutral": "#878579", "Positive": "#426f84"}
EXAMPLES = {
    "Delivery": "The product arrived quickly and worked exactly as expected.",
    "Durability": "Terrible quality. It stopped working after two days.",
    "Mixed feedback": "The product is okay, but nothing special.",
    "Negation": "It didn't work at all.",
    "Write your own": "",
}


def table(name):
    """Read a small table exported by the notebook."""
    return pd.read_csv(TABLES / f"{name}.csv")


def bars(rows):
    """Display labelled shares on a common zero-to-one scale."""
    items = []
    for label, share, value, colour in rows:
        items.append(
            f'<div style="display:flex;justify-content:space-between;gap:1rem">'
            f'<span>{escape(label)}</span><strong>{escape(value)}</strong></div>'
            '<div style="background:#8193a329;border-radius:4px;margin:5px 0 17px">'
            f'<div style="height:12px;border-radius:4px;width:{share:.4%};'
            f'background:{colour}"></div></div>'
        )
    st.html("".join(items))


def overview():
    coverage = table("text-coverage").set_index("rating")
    split = table("sentiment-train-test-summary")
    counts = coverage["usable_reviews"]
    total = counts.sum()
    low = counts.loc[[1, 2]].sum()
    middle = counts.loc[3]
    high = counts.loc[[4, 5]].sum()
    st.header("Overview")
    st.caption("Amazon Reviews 2023 · All Beauty · English reviews retained for analysis")
    a, b, c, d = st.columns(4)
    a.metric("Reviews", f"{total:,}")
    b.metric("Parent products", f"{split.products.sum():,}")
    c.metric("Average rating", f"{(counts * counts.index).sum() / total:.2f} / 5")
    d.metric("One to three stars", f"{low + middle:,}")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Rating distribution")
        bars([
            (f"{i} star" if i == 1 else f"{i} stars", counts[i] / total,
             f"{counts[i]:,} · {counts[i] / total:.1%}", "#426f84")
            for i in range(5, 0, -1)
        ])
    with right:
        st.subheader("Sentiment by rating")
        bars([
            (f"{label} · {stars}", n / total, f"{n:,} · {n / total:.1%}", COLOURS[label])
            for label, stars, n in [
                ("Negative", "1–2 stars", low), ("Neutral", "3 stars", middle),
                ("Positive", "4–5 stars", high)
            ]
        ])
        st.caption("These groups use the stars customers gave. A high rating can still accompany a complaint.")
    st.info(f"Explore Product Issues to see what customers described in the {low + middle:,} reviews with one to three stars.")
    with st.expander("How well did the classifier perform?"):
        metrics = table("sentiment-class-metrics")
        st.write(f"The test covered {metrics.reviews.sum():,} reviews of products held out from training. "
                 "Three-star reviews were particularly difficult to recognise.")
        for row in metrics.itertuples():
            st.write(f"Of reviews rated {row.sentiment}, the model identified {row.recall:.1%} correctly.")


def issues():
    topics = table("topic-summary")
    examples = table("representative-topic-reviews")
    total = topics.reviews.sum()
    st.header("Product Issues")
    st.caption(f"{total:,} reviews with one to three stars · Each review is counted under its strongest topic.")
    selected = st.selectbox("Explore a topic", topics.topic_label.tolist())
    row = topics.loc[topics.topic_label == selected].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Reviews in this topic", f"{row.reviews:,}")
    b.metric("Parent products", f"{row.products:,}")
    c.metric("One or two stars", f"{row.negative_share:.1%}")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Share of one- to three-star reviews")
        bars([
            (t.topic_label, t.reviews / total, f"{t.reviews / total:.1%}",
             "#b44e32" if t.topic_label == selected else "#426f84")
            for t in topics.sort_values("reviews", ascending=False).itertuples()
        ])
        st.caption("The highlighted topic is selected above. These shares describe reviews and cannot establish product failure rates.")
    with right:
        st.subheader("What customers wrote")
        for review in examples.loc[examples.topic_label == selected].itertuples():
            with st.container(border=True):
                st.caption(f"Customer rating · {int(review.rating)} / 5")
                st.html(f'<div style="overflow-wrap:anywhere">{escape(str(review.analysis_text))}</div>')
        st.caption("A review can mention several issues. Check the wording before acting on a topic label.")


def choose_example():
    st.session_state.review = EXAMPLES[st.session_state.example]


def analyse():
    st.header("Sentiment Analysis")
    st.caption("Choose an example or enter an English review. The review stays on this computer.")
    st.selectbox("Example", list(EXAMPLES), key="example", on_change=choose_example)
    if "review" not in st.session_state:
        choose_example()
    text = st.text_area("Review", key="review", max_chars=10_000, height=120)
    if not st.button("Analyse review", type="primary"):
        return
    if not text.strip():
        st.warning("Enter a review or choose an example.")
        return

    try:
        with st.spinner("Analysing the review…"):
            start = perf_counter()
            response = requests.post(
                f"{API_URL}/predict", json={"text": text}, timeout=(3, 25)
            )
            elapsed = (perf_counter() - start) * 1000
        if response.status_code == 400:
            st.warning("Please include some words in English and try again.")
            return
        response.raise_for_status()
        result = response.json()
        sentiment = result["sentiment"].title()
        scores = {label: float(result["probabilities"][label.lower()]) for label in COLOURS}
        if sentiment not in scores or any(not 0 <= value <= 1 for value in scores.values()):
            raise ValueError("Invalid prediction")
    except requests.exceptions.Timeout:
        st.warning("The analysis took too long. Please try again.")
        return
    except (requests.exceptions.JSONDecodeError, ValueError, TypeError, KeyError, AttributeError):
        st.error("The service returned an unreadable result. Please try again.")
        return
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the sentiment service. Check that Azure Functions is running.")
        with st.expander("Connection details"):
            st.text(f"Health check · {API_URL}/health")
        return
    except requests.exceptions.HTTPError as error:
        st.error(f"The sentiment service returned HTTP {error.response.status_code}. "
                 "Check the function logs.")
        return
    except requests.RequestException:
        st.error("The sentiment service is unavailable. Please try again in a moment.")
        return

    a, b = st.columns([1, 2], gap="large")
    with a:
        st.metric("Predicted sentiment", sentiment)
        st.metric("Top model score", f"{scores[sentiment]:.2%}")
    with b:
        bars([(label, score, f"{score:.2%}", COLOURS[label]) for label, score in scores.items()])
    st.caption("The scores indicate which rating group best matches the wording. They do not measure the likelihood of a product fault.")
    with st.expander("Technical details", expanded=False):
        st.text(f"POST /api/predict  ·  HTTP {response.status_code}  ·  {elapsed:.0f} ms")
        st.text(f"Model version  {result.get('model_version') or 'Unavailable'}")
        st.json(result)


def assistant():
    from investigation import investigate
    investigate()


st.set_page_config(page_title="Product Issue Identification", layout="wide")
pages = {"Overview": overview, "Product Issues": issues, "Sentiment Analysis": analyse,
         "Investigation Assistant": assistant}
page = st.sidebar.radio("Navigation", list(pages))
st.title("Identifying Product Issues in Customer Reviews")
try:
    pages[page]()
except (FileNotFoundError, KeyError, pd.errors.EmptyDataError) as error:
    st.error(f"Check the notebook exports in notebooks/output/tables/. Missing or invalid input: {error}")
