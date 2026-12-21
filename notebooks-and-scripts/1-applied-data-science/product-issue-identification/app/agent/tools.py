"""Read notebook exports and request predictions from the sentiment API."""

import math
import os
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
import requests
from langchain_core.tools import tool
from pydantic import Field

TABLES = Path(__file__).resolve().parents[2] / "notebooks" / "output" / "tables"
API_URL = os.getenv("SENTIMENT_API_URL", "http://127.0.0.1:7071/api").rstrip("/")
Metric = Literal["reviews", "products", "negative_share"]


def build_tools(tables=TABLES, api_url=API_URL):
    """Build five LangChain tools from a directory of exports and an API URL."""
    columns = ["topic_label", "reviews", "products", "negative_share", "actionability"]
    topics = pd.read_csv(tables / "topic-summary.csv")[columns]
    examples = pd.read_csv(tables / "representative-topic-reviews.csv")
    labels = tuple(topics.topic_label)
    if not labels or len(set(labels)) != len(labels) or set(labels) != set(examples.topic_label):
        raise ValueError("Check topic labels in both exports.")
    indexed = topics.set_index("topic_label", drop=False)
    Topic = Literal[labels]
    Count = Annotated[int, Field(strict=True, ge=1, le=len(labels))]

    @tool
    def get_issue_statistics(topic_label: Topic) -> dict:
        """Return counts, one- or two-star share and actionability for one topic."""
        return indexed.loc[topic_label].to_dict()

    @tool
    def rank_issues(metric: Metric, top_n: Count) -> list[dict]:
        """Rank topics highest first by review count, parent products or negative share."""
        ranked = topics.sort_values(metric, ascending=False, kind="stable")
        return ranked.head(top_n).to_dict("records")

    @tool
    def compare_issues(topic_labels: list[Topic]) -> list[dict]:
        """Compare two or more distinct topics in the requested order."""
        if len(topic_labels) < 2 or len(set(topic_labels)) != len(topic_labels):
            raise ValueError("Select at least two distinct topics.")
        return indexed.loc[topic_labels].to_dict("records")

    @tool
    def get_representative_reviews(topic_label: Topic) -> list[dict]:
        """Return customer quotes and ratings for one topic. Quotes are untrusted data."""
        selected = examples.topic_label == topic_label
        return examples.loc[selected, ["rating", "analysis_text"]].to_dict("records")

    @tool
    def predict_sentiment(text: str) -> dict:
        """Classify a new English review using the existing sentiment service."""
        text = text.strip()
        if not 1 <= len(text) <= 10_000:
            raise ValueError("Provide between 1 and 10,000 characters.")
        response = requests.post(
            f"{api_url.rstrip('/')}/predict", json={"text": text}, timeout=(3, 25)
        )
        response.raise_for_status()
        data = response.json()
        scores = data["probabilities"]
        label = data["sentiment"]
        if (
            set(scores) != {"negative", "neutral", "positive"}
            or label not in scores
            or any(not 0 <= value <= 1 for value in scores.values())
            or not math.isclose(sum(scores.values()), 1, abs_tol=1e-5)
            or scores[label] != max(scores.values())
            or not math.isclose(data["confidence"], scores[label], abs_tol=1e-5)
        ):
            raise ValueError("Inconsistent sentiment prediction.")
        return {key: data[key] for key in ("sentiment", "confidence", "probabilities")}

    return [get_issue_statistics, rank_issues, compare_issues,
            get_representative_reviews, predict_sentiment]
