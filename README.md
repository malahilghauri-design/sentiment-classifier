# Intelligent Multi-Class Natural Language Text Sentiment Classifier

A text classification model that predicts whether a piece of text is
**negative**, **neutral**, or **positive**. Built with Python and
scikit-learn for an AI internship submission.

## Headline comparison

Question: how far do the trained models get past simple baselines on
the same test tweets? Official TweetEval split: 45,615 training
tweets, 12,284 test tweets. B0 and B1 were run 12 December 2026 with
`python3 scripts/run_comparison.py`. P1 and P2 are the recorded full
training run in `outputs/metrics.json`. Full data:
`outputs/comparison.json`. Figure: `outputs/comparison.png`.

| Condition | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| B0 majority class | 0.4833 | 0.2172 | not recorded |
| B1 TF-IDF plus Complement Naive Bayes, no lemmatisation | 0.5660 | 0.5681 | 0.5632 |
| P1 Logistic Regression, shipped | 0.5884 | 0.5839 | 0.5865 |
| P2 Linear SVM | 0.5745 | 0.5696 | 0.5755 |

Honest reading: Logistic Regression leads, but only by 0.0158 macro
F1 over the Naive Bayes baseline with no lemmatisation. About 41% of
test tweets are still classified wrong. Claims and evidence:
`docs/CLAIMS_LEDGER.md`. Reproduction steps: `REPRODUCIBILITY.md`.

## Demo

Open `demo/index.html` locally, or view the raw file at
https://raw.githubusercontent.com/malahilghauri-design/sentiment-classifier/main/demo/index.html
The demo replays the recorded comparison below; it does not run a live model.

## Dataset

TweetEval sentiment (Cardiff NLP, `cardiffnlp/tweet_eval`), the official split. See `data/DATASET.md` for the full source note.

The train split holds 45,615 tweets (negative 7,093, neutral 20,673,
positive 17,849). The test split holds 12,284 tweets (negative 3,972,
neutral 5,937, positive 2,375).

Note that the class balance differs between the two splits: neutral is
the largest class in both, while positive is the second largest in
training (17,849) but the smallest in testing (2,375).
That is why macro F1, which treats every class equally, is the main
metric here, not accuracy alone.

## Method

1. **Preprocessing** (`src/preprocessing.py`): lowercase, remove URLs
   and @mentions, keep hashtag words, remove English stop words while
   keeping negation words (`not`, `no`, `nor`, `never`), then
   lemmatize each word with its part of speech (WordNet).
   Negations are kept on purpose: removing "not" would turn
   "not good" into "good".
2. **Features**: TF-IDF, word uni-grams and bi-grams, 30,000 features,
   minimum document frequency 2, sublinear term frequency.
3. **Models**: Logistic Regression and a Linear Support Vector Machine,
   both with `class_weight="balanced"` because the negative class is
   smaller. Both are trained on the train split and evaluated on the
   untouched test split.
4. **Deployed model**: Logistic Regression. It had the higher macro F1
   and it returns per-class probabilities, which the web interface
   shows as confidence scores.

## Measured results (test set, 12,284 tweets)

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| Logistic Regression | 0.5884 | 0.5839 | 0.5865 |
| Linear SVM | 0.5745 | 0.5696 | 0.5755 |

Per-class scores, Logistic Regression (deployed model):

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| negative | 0.5427 | 0.7148 | 0.6170 | 3,972 |
| neutral | 0.6615 | 0.5131 | 0.5779 | 5,937 |
| positive | 0.5486 | 0.5655 | 0.5569 | 2,375 |

Per-class scores, Linear SVM:

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| negative | 0.5651 | 0.5881 | 0.5764 | 3,972 |
| neutral | 0.6287 | 0.5504 | 0.5870 | 5,937 |
| positive | 0.4922 | 0.6118 | 0.5455 | 2,375 |

The full classification reports are in
`outputs/classification_report.txt`, the numbers in
`outputs/metrics.json`, and the confusion matrix in
`outputs/confusion_matrix.png`. Nothing here is rounded up or
estimated: these are the exact numbers from the run.

## How to run

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
python scripts/download_nltk_data.py   # stopwords, wordnet, tagger
bash run_train.sh                      # train and evaluate
bash run_app.sh                        # web interface on http://127.0.0.1:5000
```

Then open http://127.0.0.1:5000, create an account, and log in.
Configuration comes from environment variables, for example:

```bash
SECRET_KEY="a long random value" ADMIN_EMAIL="you@example.com" bash run_app.sh
```

`SECRET_KEY` signs session cookies and must be set outside local
development. The account matching `ADMIN_EMAIL` receives the admin
role. When `ADMIN_EMAIL` is not set, the first registered account
becomes admin. `DATABASE_PATH` can point the local SQLite user
database elsewhere; by default it is created at `instance/users.db`.

Run the tests with:

```bash
./venv/bin/python -m pytest tests/ -v
```

## Web interface

The Flask app lets a logged in user type or paste text and see the
predicted sentiment, the confidence, and the probability of every
class. Admin users also see the measured evaluation results, the
confusion matrix, a metrics endpoint and retraining information.
Retraining itself is a local command line step, never a web action.
The design is black with a deep red accent, clean and readable.

## Accounts, roles and security

Registration and login use salted Werkzeug password hashes stored
in a local SQLite database with parameterized queries. Normal users
can run predictions. Admins can also view the model metrics and
retraining information, and normal users receive a generic 403
response on admin routes. A firewall layer adds security response
headers, CSRF tokens, rate limiting on login, registration and
prediction requests, strict input validation, a request size limit
and generic error responses. Submitted text is not stored.

`ARCHITECTURE.md` describes the system design, data flow, model
pipeline and auth design. `PRD.md` covers the problem, users,
requirements, metrics and limitations. `SECURITY.md` covers the
threat model, the controls and what is intentionally not stored.

## Project structure

```
app.py                  Flask web interface and routes
src/
  preprocessing.py      cleaning, stop-word removal, lemmatization
  train.py              training, evaluation, saving outputs
  predict.py            loading the model, predicting new text
  auth.py               user accounts in local SQLite, hashed passwords
  security.py           firewall: headers, rate limits, validation
static/                 interface styling and small script
templates/              classifier, login, register and admin pages
tests/                  pytest suite (preprocessing, model, web, auth, security)
ARCHITECTURE.md         system design, data flow, auth design
PRD.md                  problem, users, requirements, limitations
SECURITY.md             threat model and controls
data/                   TweetEval train/test files + source note
models/model.pkl        trained Logistic Regression pipeline
outputs/                metrics.json, classification report, confusion matrix
scripts/                NLTK data download helper
```

## Limitations

1. This is a TF-IDF baseline, not a transformer model. It scores words,
  not meaning, so sarcasm, irony and slang often fool it.
2. It was trained on tweets, so it works best on short informal text.
  Long formal text is outside its training domain.
3. Neutral recall is the weakest (0.5131): the model often calls
  neutral tweets negative or positive. The class balance shift between
  the train and test splits makes this worse.
4. The model has no memory of context beyond two-word phrases, and it
  cannot explain why it chose a label beyond the cleaned text it saw.
5. Possible next steps: tune the regularization strength, try character
  n-grams, or fine-tune a small transformer on the same split and
  compare honestly.

## License

MIT. See `LICENSE`.
