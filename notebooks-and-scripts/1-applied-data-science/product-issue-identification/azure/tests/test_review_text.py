from unittest.mock import Mock, patch

import numpy as np

from src.predictor import SentimentPredictor
from src.review_text import normalise_review_text


def test_review_normalisation():
    assert normalise_review_text("It didn’t <b>work</b>! https://example.org") == "it did not work"
    assert normalise_review_text("[[IMAGEID:123]] GOOD &amp; cheap") == "good cheap"


def test_service_normalises_both_predictions():
    pipeline = Mock()
    pipeline.classes_ = np.array(["negative", "neutral", "positive"])
    pipeline.predict.return_value = np.array(["negative"])
    pipeline.predict_proba.return_value = np.array([[0.8, 0.1, 0.1]])

    with patch("src.predictor.load_pipeline", return_value=pipeline), patch(
        "src.predictor.load_metadata", return_value={}
    ):
        predictor = SentimentPredictor()
        predictor.predict("It didn’t <b>work</b>!")

    pipeline.predict.assert_called_once_with(["it did not work"])
    pipeline.predict_proba.assert_called_once_with(["it did not work"])

    with np.testing.assert_raises(ValueError):
        predictor.predict("<br>")
