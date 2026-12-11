"""Tests for the model pipeline and the prediction helper."""

import os

import pytest
from sklearn.linear_model import LogisticRegression

from src.predict import predict
from src.preprocessing import preprocess_batch
from src.train import LABELS, build_pipeline

TINY_TEXTS = [
    "I love this, it is wonderful and amazing",
    "This is fantastic, I am so happy with it",
    "Great product, highly recommended to everyone",
    "Absolutely brilliant, best thing ever",
    "It was a normal day, nothing special happened",
    "The meeting is at three in the main hall",
    "She walked to the shop and bought some bread",
    "The report was filed on Tuesday morning",
    "I hate this, it is terrible and awful",
    "Worst experience ever, completely disappointed",
    "This is horrible, I will never come back",
    "So bad, a total waste of money",
]
TINY_LABELS = [2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0]


def test_pipeline_trains_and_predicts_valid_labels():
    pipe = build_pipeline(LogisticRegression(alpha=1.0, max_iter=1000))
    x = preprocess_batch(TINY_TEXTS)
    pipe.fit(x, TINY_LABELS)
    preds = pipe.predict(x)
    assert len(preds) == len(TINY_LABELS)
    assert set(preds.tolist()) <= {0, 1, 2}
    probs = pipe.predict_proba(x)
    assert probs.shape == (len(TINY_LABELS), 3)
    for row in probs:
        assert abs(row.sum() - 1.0) < 1e-6


def test_pipeline_beats_chance_on_tiny_data():
    # Smoke test only: with 12 documents, min_df=2 drops most features,
    # so this checks the pipeline learns better than chance (1/3),
    # not model quality. Real quality is measured on the 12,284-row
    # test set in src/train.py.
    pipe = build_pipeline(LogisticRegression(alpha=1.0, max_iter=1000))
    x = preprocess_batch(TINY_TEXTS)
    pipe.fit(x, TINY_LABELS)
    acc = pipe.score(x, TINY_LABELS)
    assert acc > 1 / 3


def test_predict_empty_input_returns_none():
    assert predict("") is None
    assert predict("   ") is None


def test_labels_are_the_three_classes():
    assert LABELS == ["negative", "neutral", "positive"]


def test_predict_real_text_after_training():
    """Needs a trained model; skipped until training has run."""
    model_path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "models", "model.pkl")
    if not os.path.exists(model_path):
        pytest.skip("model not trained yet")
    result = predict("I love this, it is wonderful")
    assert result is not None
    assert result["label"] in LABELS
    assert 0.0 <= result["confidence"] <= 1.0
    assert abs(sum(result["probabilities"].values()) - 1.0) < 0.01
