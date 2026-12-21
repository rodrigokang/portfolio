"""Regression checks for the portfolio exports and the HTTP contract."""

import unittest
from unittest.mock import patch

from agent.tools import build_tools

DURABILITY = "Limited durability or staying power"
HAIR = "Hair-product quality concerns"


class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = {t.name: t for t in build_tools(api_url="http://test/api")}

    def test_statistics(self):
        row = self.tools["get_issue_statistics"].invoke({"topic_label": DURABILITY})
        self.assertEqual(row["reviews"], 1122)

    def test_rank(self):
        for metric, first in [("products", 6259), ("reviews", 8176),
                              ("negative_share", 668 / 705)]:
            rows = self.tools["rank_issues"].invoke({"metric": metric, "top_n": 2})
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(rows[0][metric], first)

    def test_invalid_rank(self):
        for n in [True, "2", 0, 6]:
            with self.assertRaises(ValueError):
                self.tools["rank_issues"].invoke({"metric": "reviews", "top_n": n})

    def test_compare(self):
        rows = self.tools["compare_issues"].invoke({"topic_labels": [HAIR, DURABILITY]})
        self.assertEqual([r["reviews"] for r in rows], [1739, 1122])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.tools["compare_issues"].invoke({"topic_labels": [HAIR, HAIR]})

    def test_examples(self):
        rows = self.tools["get_representative_reviews"].invoke({"topic_label": HAIR})
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["analysis_text"] for row in rows))

    def test_unknown(self):
        with self.assertRaises(ValueError):
            self.tools["get_issue_statistics"].invoke({"topic_label": "unknown"})

    @patch("agent.tools.requests.post")
    def test_prediction(self, post):
        post.return_value.json.return_value = {
            "sentiment": "negative", "confidence": 0.8,
            "probabilities": {"negative": 0.8, "neutral": 0.1, "positive": 0.1},
        }
        result = self.tools["predict_sentiment"].invoke({"text": "It broke."})
        self.assertEqual(result["sentiment"], "negative")
        post.assert_called_once_with("http://test/api/predict",
                                     json={"text": "It broke."}, timeout=(3, 25))
        post.return_value.json.return_value["confidence"] = 0.2
        with self.assertRaises(ValueError):
            self.tools["predict_sentiment"].invoke({"text": "It broke."})

    @patch("agent.tools.requests.post")
    def test_empty_review(self, post):
        with self.assertRaises(ValueError):
            self.tools["predict_sentiment"].invoke({"text": " "})
        post.assert_not_called()
