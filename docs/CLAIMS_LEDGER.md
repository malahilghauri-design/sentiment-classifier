# Claims Ledger: Sentiment Classifier

Dataset: TweetEval sentiment, official split, 45,615 training tweets
and 12,284 test tweets. B0 and B1 run 12 December 2026. P1 and P2
from the recorded training run in `outputs/metrics.json`.

| Claim | Evidence | Status |
| --- | --- | --- |
| B0 majority class accuracy 0.4833, macro F1 0.2172 | `outputs/comparison.json` | supported |
| B1 Complement Naive Bayes accuracy 0.5660, macro F1 0.5681 | `outputs/comparison.json` | supported |
| P1 Logistic Regression accuracy 0.5884, macro F1 0.5839 | `outputs/metrics.json`, `outputs/comparison.json` | supported |
| P2 Linear SVM accuracy 0.5745, macro F1 0.5696 | `outputs/metrics.json`, `outputs/comparison.json` | supported |
| Neutral recall 0.5131 is the weakest class recall for P1 | `outputs/metrics.json` | supported |
| Accuracy on long formal text or other platforms | no such test data measured | not claimed |
