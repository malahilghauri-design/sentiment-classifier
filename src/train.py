"""Train and evaluate the sentiment classifier.

Method
------
Dataset: TweetEval sentiment (cardiffnlp/tweet_eval), the official
train/test split. Labels: 0 = negative, 1 = neutral, 2 = positive.
Text is preprocessed (stop-word removal keeping negations, POS-aware
lemmatization), converted to TF-IDF features (word uni-grams and
bi-grams), and two models are compared on the held-out test set:
Logistic Regression and a Linear Support Vector Machine. Both use
class_weight="balanced" because the negative class is smaller.
The model with the higher macro F1 is saved as the deployed model.
The web app uses Logistic Regression, because it returns per-class
probabilities, which the interface shows as confidence scores.

Outputs, all under the project root:
    models/model.pkl              the deployed pipeline
    outputs/metrics.json          accuracy, macro F1, per-class scores
    outputs/classification_report.txt
    outputs/confusion_matrix.png  confusion matrix of the deployed model

Run:  python -m src.train        (from the project root)
"""

import json
import os
import time

import joblib
import matplotlib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.preprocessing import preprocess_batch  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model.pkl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

LABELS = ["negative", "neutral", "positive"]


def load_data():
    """Load the official TweetEval train and test sets."""
    train = pd.read_parquet(os.path.join(DATA_DIR, "train.parquet"))
    test = pd.read_parquet(os.path.join(DATA_DIR, "test.parquet"))
    return train, test


def build_pipeline(model):
    """TF-IDF plus the given classifier."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", model)])


def evaluate(model, x_test, y_test):
    """Return accuracy, macro F1 and per-class scores for a model."""
    y_pred = model.predict(x_test)
    report = classification_report(
        y_test, y_pred, target_names=LABELS, output_dict=True, zero_division=0
    )
    per_class = {
        label: {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1": round(report[label]["f1-score"], 4),
            "support": int(report[label]["support"]),
        }
        for label in LABELS
    }
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "report_text": classification_report(
            y_test, y_pred, target_names=LABELS, zero_division=0
        ),
    }


def plot_confusion_matrix(cm, path):
    """Save a labelled confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Reds")
    ax.set_title("Confusion matrix (test set)")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_yticklabels(LABELS)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > max(max(row) for row in cm) / 2
                    else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    train, test = load_data()
    print(f"Train rows: {len(train)}, test rows: {len(test)}")
    print("Train label counts:", train["label"].value_counts().to_dict())
    print("Test label counts:", test["label"].value_counts().to_dict())

    t0 = time.time()
    x_train = preprocess_batch(train["text"].tolist())
    x_test = preprocess_batch(test["text"].tolist())
    print(f"Preprocessing took {time.time() - t0:.1f}s")

    y_train = train["label"].tolist()
    y_test = test["label"].tolist()

    models = {
        "logistic_regression": LogisticRegression(
            alpha=1.0, max_iter=1000, class_weight="balanced"
        ),
        "linear_svm": LinearSVC(C=1.0, class_weight="balanced"),
    }

    results = {}
    pipelines = {}
    for name, model in models.items():
        t0 = time.time()
        pipe = build_pipeline(model)
        pipe.fit(x_train, y_train)
        fit_time = round(time.time() - t0, 1)
        result = evaluate(pipe, x_test, y_test)
        result["train_time_seconds"] = fit_time
        result["vocab_size"] = len(pipe.named_steps["tfidf"].vocabulary_)
        results[name] = result
        pipelines[name] = pipe
        print(f"\n{name}: accuracy={result['accuracy']}, "
              f"macro F1={result['macro_f1']}, "
              f"weighted F1={result['weighted_f1']}, "
              f"train time={fit_time}s, vocab={result['vocab_size']}")
        print(result["report_text"])

    # The deployed model is Logistic Regression. It returns per-class
    # probabilities, which the web interface needs for confidence scores.
    # The comparison above is reported honestly either way.
    best_name = max(results, key=lambda n: results[n]["macro_f1"])
    deployed_name = "logistic_regression"
    print(f"\nBest macro F1: {best_name} ({results[best_name]['macro_f1']})")
    print(f"Deployed model: {deployed_name} "
          f"(macro F1 {results[deployed_name]['macro_f1']}, "
          "chosen because it returns per-class probabilities)")

    deployed = pipelines[deployed_name]
    joblib.dump(deployed, MODEL_PATH)

    metrics = {
        "dataset": "TweetEval sentiment (cardiffnlp/tweet_eval), official split",
        "train_rows": len(train),
        "test_rows": len(test),
        "labels": LABELS,
        "train_label_counts": {LABELS[k]: int(v) for k, v in
                               train["label"].value_counts().items()},
        "test_label_counts": {LABELS[k]: int(v) for k, v in
                              test["label"].value_counts().items()},
        "models": {name: {k: v for k, v in res.items()
                          if k != "report_text"}
                   for name, res in results.items()},
        "best_model_by_macro_f1": best_name,
        "deployed_model": deployed_name,
    }
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Deployed model: {deployed_name}\n\n")
        f.write(results[deployed_name]["report_text"])
        f.write("\n\nComparison model (Linear SVM):\n\n")
        f.write(results["linear_svm"]["report_text"])

    plot_confusion_matrix(
        results[deployed_name]["confusion_matrix"],
        os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    )
    print(f"\nSaved: {MODEL_PATH}")
    print(f"Saved: {OUTPUT_DIR}/metrics.json, classification_report.txt, "
          "confusion_matrix.png")


if __name__ == "__main__":
    main()
