"""Streamlit checks with real topic exports and scripted model replies."""

from pathlib import Path
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

MAIN = Path(__file__).resolve().parents[1] / "main.py"


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(MAIN), default_timeout=20).run()
        self.app.sidebar.radio[0].set_value("Investigation Assistant").run()

    def test_comparison_and_clear(self):
        app = self.app
        app.button[1].click().run()
        self.assertFalse(app.exception)
        self.assertIn("73.08%", app.text[-1].value)
        self.assertEqual(len(app.dataframe[0].value), 2)
        app.sidebar.button[0].click().run()
        self.assertFalse(app.chat_message)

    @patch("agent.graph.ChatOllama.invoke")
    def test_quote(self, invoke):
        invoke.return_value = AIMessage(content="", tool_calls=[{
            "name": "rank_issues", "id": "a",
            "args": {"metric": "negative_share", "top_n": 1},
        }])
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("Waste of money.", self.app.text[1].value)
        self.assertEqual(invoke.call_count, 1)

    @patch("agent.graph.ChatOllama.invoke", side_effect=ConnectionError)
    def test_offline(self, invoke):
        self.app.chat_input[0].set_value("How many reviews mention durability?").run()
        self.assertFalse(self.app.exception)
        self.assertIn("Ollama", self.app.error[0].value)

    @patch("requests.post")
    def test_service_connection(self, post):
        import requests
        post.side_effect = requests.ConnectionError()
        self.app.sidebar.radio[0].set_value("Sentiment Analysis").run()
        self.app.button[0].click().run()
        self.assertIn("Cannot connect", self.app.error[0].value)
        self.assertIn("/health", self.app.text[-1].value)

    @patch("requests.post")
    def test_service_status(self, post):
        import requests
        post.return_value = requests.Response()
        post.return_value.status_code = 503
        self.app.sidebar.radio[0].set_value("Sentiment Analysis").run()
        self.app.button[0].click().run()
        self.assertIn("HTTP 503", self.app.error[0].value)

    @patch("agent.tools.requests.post")
    @patch("agent.graph.ChatOllama.invoke")
    def test_assistant_sentiment(self, invoke, post):
        review = "Terrible quality. It stopped working after two days."
        question = "Classify the sentiment of the following customer review:\n" + review
        invoke.side_effect = [
            AIMessage(content="", tool_calls=[{
                "name": "predict_sentiment", "id": "prediction", "args": {"text": review}
            }]),
            AIMessage(content=f'The sentiment of "{review}" is negative.'),
        ]
        post.return_value.json.return_value = {
            "sentiment": "negative", "confidence": 0.978192,
            "probabilities": {"negative": 0.978192, "neutral": 0.013904, "positive": 0.007904},
        }
        self.app.chat_input[0].set_value(question).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.warning)
        self.assertEqual(post.call_args.kwargs["json"], {"text": review})
        self.assertEqual(invoke.call_count, 1)
        self.assertIn("Negative", self.app.text[1].value)
        self.assertIn("97.82%", self.app.text[1].value)

    @patch("agent.graph.ChatOllama.invoke")
    def test_ranking_markdown(self, invoke):
        answer = "1. **Poor value for money** – 705 reviews"
        invoke.side_effect = [
            AIMessage(content="", tool_calls=[{
                "name": "rank_issues", "id": "rank",
                "args": {"metric": "negative_share", "top_n": 1},
            }]),
            AIMessage(content=answer),
        ]
        self.app.chat_input[0].set_value("Rank topics by negative share.").run()
        self.assertFalse(self.app.exception)
        self.assertIn(answer, [m.value for m in self.app.markdown])
