"""Exercise LangGraph with scripted model decisions and real CSV exports."""

import unittest
from unittest.mock import Mock, patch

import requests
from langchain_core.messages import AIMessage, ToolMessage

from agent.graph import MAX_CALLS, build_graph


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"id": "test", "name": name, "args": args}])


def rank(n=1):
    return call("rank_issues", metric="negative_share", top_n=n)


def run_graph(*replies, question="Find the top negative share and an example."):
    model = Mock()
    model.bind_tools.return_value.invoke.side_effect = replies
    return build_graph(model).invoke({"question": question})


class GraphTests(unittest.TestCase):
    def test_chain(self):
        state = run_graph(rank(), call("get_representative_reviews",
                                      topic_label="Poor value for money"),
                          AIMessage(content="draft</think>705 reviews"))
        first, second = state["evidence"]
        self.assertEqual(first["result"][0]["topic_label"], second["args"]["topic_label"])
        self.assertEqual(first["result"][0]["reviews"], 705)
        self.assertIn("Waste of money.", second["result"][0]["analysis_text"])
        self.assertIsInstance(state["messages"][-1], ToolMessage)
        self.assertEqual(state["status"], "answered")
        self.assertEqual(state["answer"], "705 reviews")

    def test_no_evidence(self):
        state = run_graph(AIMessage(content="Unsupported claim"), question="Weather?")
        self.assertEqual(state["status"], "no_data")
        self.assertNotIn("Unsupported", state["answer"])

    def test_duplicate(self):
        state = run_graph(rank(), rank())
        self.assertEqual(state["status"], "repeated")
        self.assertEqual(len(state["evidence"]), 1)

    def test_invalid_arguments(self):
        self.assertEqual(run_graph(rank(9))["status"], "invalid")

    def test_unknown_tool(self):
        self.assertEqual(run_graph(call("weather"), call("weather"))["status"], "invalid")

    def test_budget(self):
        state = run_graph(*(rank(i) for i in range(1, MAX_CALLS + 2)))
        self.assertEqual(state["status"], "limit")
        self.assertEqual(len(state["evidence"]), MAX_CALLS)

    def test_incomplete_answer(self):
        state = run_graph(rank(), AIMessage(content="<think>unfinished"))
        self.assertEqual(state["status"], "invalid")

    @patch("agent.tools.requests.post")
    def test_invented_review(self, post):
        state = run_graph(call("predict_sentiment", text="It broke"))
        self.assertEqual(state["status"], "invalid")
        post.assert_not_called()

    @patch("agent.tools.requests.post", side_effect=requests.Timeout)
    def test_api_timeout(self, post):
        state = run_graph(call("predict_sentiment", text="It broke"),
                          question="Classify: It broke")
        self.assertEqual(state["status"], "unavailable")

    def test_corrected_keys(self):
        state = run_graph(call("rank_issues", metric="reviews", limit=1),
                          rank(), AIMessage(content="705 reviews"))
        self.assertEqual(state["status"], "answered")
        self.assertTrue(state["retried"])
        error = state["trace"][0]["rejected"][0]
        self.assertEqual(error["missing"], ["top_n"])
        self.assertEqual(error["extra"], ["limit"])
        self.assertEqual(len(state["evidence"]), 1)

    def test_batch_rejected_before_execution(self):
        bad = AIMessage(content="", tool_calls=[
            {"id": "a", "name": "rank_issues", "args": {"metric": "reviews", "top_n": 1}},
            {"id": "b", "name": "unknown", "args": {}},
        ])
        state = run_graph(bad, rank(), AIMessage(content="705 reviews"))
        self.assertEqual(len(state["evidence"]), 1)
        self.assertEqual(state["trace"][0]["rejected"][0]["error"], "unknown_tool")

    def test_partial_batch(self):
        batch = AIMessage(content="", tool_calls=[
            {"id": "a", "name": "rank_issues", "args": {"metric": "reviews", "top_n": 1}},
            {"id": "b", "name": "rank_issues", "args": {"metric": "reviews", "top_n": 0}},
        ])
        state = run_graph(batch)
        self.assertEqual(state["status"], "invalid")
        self.assertEqual(len(state["evidence"]), 1)

    def test_no_retry(self):
        model = Mock()
        model.bind_tools.return_value.invoke.return_value = call("weather")
        result = build_graph(model, retry=False).invoke({"question": "Weather?"})
        self.assertEqual(result["status"], "invalid")
        self.assertFalse(result["retried"])

    @patch("agent.tools.requests.post")
    def test_prediction_uses_api_label(self, post):
        for label in ("negative", "neutral", "positive"):
            with self.subTest(label=label):
                scores = dict.fromkeys(("negative", "neutral", "positive"), 0.15)
                scores[label] = 0.7
                post.return_value.json.return_value = {
                    "sentiment": label, "confidence": 0.7, "probabilities": scores,
                }
                state = run_graph(call("predict_sentiment", text="A review."),
                                  question="Classify: A review.")
                self.assertEqual(state["status"], "answered")
                self.assertIn(label.title(), state["answer"])
                self.assertIn("70.00%", state["answer"])
                self.assertEqual(state["evidence"][0]["result"]["probabilities"], scores)
                self.assertEqual([s["step"] for s in state["trace"]], ["model", "predict_sentiment"])
