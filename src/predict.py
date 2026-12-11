"""Load the trained model and predict sentiment for new text.

The deployed model is the Logistic Regression pipeline saved by
src/train.py. It returns the predicted label and a per-class
probability for negative, neutral and positive.
"""

import os

import joblib

from src.preprocessing import preprocess_text

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model.pkl")

LABELS = ["negative", "neutral", "positive"]

_model = None


def load_model():
    """Load the saved pipeline once and reuse it."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Trained model not found at " + MODEL_PATH +
                ". Run: python -m src.train"
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(text):
    """Predict sentiment for one text.

    Returns a dict with the predicted label, its confidence, and the
    probability of every class. An empty or unusable input returns
    None, so the caller can ask for real text instead of guessing.
    """
    cleaned = preprocess_text(text)
    if not cleaned:
        return None
    model = load_model()
    probs = model.predict_proba([cleaned])[0]
    best = int(probs.argmax())
    return {
        "label": LABELS[best],
        "confidence": round(float(probs[best]), 4),
        "probabilities": {
            LABELS[i]: round(float(probs[i]), 4) for i in range(len(LABELS))
        },
        "cleaned_text": cleaned,
    }


def predict_batch(texts):
    """Predict sentiment for a list of texts."""
    return [predict(t) for t in texts]
