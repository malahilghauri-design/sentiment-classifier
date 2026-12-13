"""Add baseline conditions to the sentiment comparison.

Conditions on the official TweetEval test split, 12,284 tweets:
  B0 majority class from the training split, same answer every time
  B1 TF-IDF unigrams and bigrams plus Complement Naive Bayes on
     lightly cleaned text, no lemmatisation, trained here on the
     full 45,615 tweet training split
  P1 shipped Logistic Regression, numbers read from
     outputs/metrics.json, the recorded full training run
  P2 Linear SVM, numbers read from outputs/metrics.json

Writes outputs/comparison.json and outputs/comparison.png. No model
file is saved. Run from the project root:
python3 scripts/run_comparison.py
"""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.preprocessing import clean_text  # noqa: E402


def main():
    train = pd.read_parquet(os.path.join(ROOT, "data", "train.parquet"))
    test = pd.read_parquet(os.path.join(ROOT, "data", "test.parquet"))
    majority = int(train["label"].mode()[0])
    rows = [{
        "condition": "B0 majority class",
        "accuracy": round(float(accuracy_score(
            test["label"], [majority] * len(test))), 4),
        "macro_f1": round(float(f1_score(
            test["label"], [majority] * len(test), average="macro")), 4),
    }]
    start = time.time()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                                  min_df=2, sublinear_tf=True)),
        ("clf", ComplementNB()),
    ])
    pipe.fit([clean_text(t) for t in train["text"]], train["label"])
    pred = pipe.predict([clean_text(t) for t in test["text"]])
    rows.append({
        "condition": "B1 TF-IDF plus Complement Naive Bayes, "
                     "no lemmatisation",
        "accuracy": round(float(accuracy_score(test["label"], pred)), 4),
        "macro_f1": round(float(f1_score(
            test["label"], pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(
            test["label"], pred, average="weighted")), 4),
        "train_seconds": round(time.time() - start, 1),
    })
    with open(os.path.join(ROOT, "outputs", "metrics.json")) as f:
        recorded = json.load(f)["models"]
    for condition, key in [("P1 Logistic Regression, shipped",
                            "logistic_regression"),
                           ("P2 Linear SVM", "linear_svm")]:
        rows.append({"condition": condition,
                     "accuracy": recorded[key]["accuracy"],
                     "macro_f1": recorded[key]["macro_f1"],
                     "weighted_f1": recorded[key]["weighted_f1"],
                     "train_seconds": recorded[key]["train_time_seconds"]})
    result = {"dataset": "TweetEval sentiment, official split",
              "train_rows": int(len(train)),
              "test_rows": int(len(test)), "conditions": rows}
    with open(os.path.join(ROOT, "outputs", "comparison.json"), "w") as f:
        json.dump(result, f, indent=2)
    labels = [r["condition"].split(" ", 1)[0] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], [r["accuracy"] for r in rows],
           width=0.4, label="Accuracy")
    ax.bar([i + 0.2 for i in x], [r["macro_f1"] for r in rows],
           width=0.4, label="Macro F1")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.75); ax.set_ylabel("Score on 12,284 test tweets")
    ax.set_title("Sentiment classifier comparison, TweetEval test split")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "outputs", "comparison.png"), dpi=150)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
