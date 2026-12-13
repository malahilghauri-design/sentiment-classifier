# Reproducibility: Sentiment Classifier

- Python 3.12.3, scikit-learn 1.10.0, matplotlib 3.11.2 on the
  measurement machine, 12 December 2026. Dependencies are pinned in
  `requirements.txt`.
- Data: `data/train.parquet` (45,615 tweets) and
  `data/test.parquet` (12,284 tweets), TweetEval sentiment official
  split. Source note: `data/DATASET.md`.
- Baseline comparison: `python3 scripts/run_comparison.py` trains B1
  Complement Naive Bayes on lightly cleaned text and computes B0,
  then reads P1 and P2 from `outputs/metrics.json`. It writes
  `outputs/comparison.json` and `outputs/comparison.png` and saves
  no model file.
- Full training run: `python -m src.train` retrains P1 and P2 with
  lemmatisation and rewrites the deployed model file and metrics.
  Run it only when those files should change.
- Tests: `python3 -m pytest tests/ -q`.
