"""Regression cases from the Instruct benchmark."""

import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage

from agent.graph import build_graph


def invoke(question, replies):
    model = Mock()
    model.bind_tools.return_value.invoke.side_effect = replies
    return build_graph(model).invoke({"question": question})


def ranking(n=1):
    return AIMessage(content="", tool_calls=[{
        "id": "a", "name": "rank_issues",
        "args": {"metric": "negative_share", "top_n": n}
    }])


class EvidenceTests(unittest.TestCase):
    def test_quote_after_rank(self):
        state = invoke("Which topic has the highest negative share? Give its review "
                       "count and one customer quote from that topic.", [ranking()])
        first, second = state["evidence"]
        self.assertEqual(first["result"][0]["topic_label"], second["args"]["topic_label"])
        self.assertIn(second["result"][0]["analysis_text"], state["answer"])
        self.assertIn("94.75%", state["answer"])
        self.assertIn("705", state["answer"])

    def test_named_comparison(self):
        state = invoke("Compare poor value for money and limited durability in terms "
                       "of review volume and negative share.", [])
        self.assertEqual(state["evidence"][0]["name"], "compare_issues")
        for value in ("1,122", "73.08%", "705", "94.75%"):
            self.assertIn(value, state["answer"])

    def test_missing_source(self):
        state = invoke("List two topics with quotes.",
                       [ranking(2), AIMessage(content="No quotes")])
        self.assertEqual(state["status"], "unverified")

    def test_unsupported_quote(self):
        state = invoke("Show the top topic.",
                       [ranking(), AIMessage(content='Customer said "invented text"')])
        self.assertEqual(state["status"], "unverified")
