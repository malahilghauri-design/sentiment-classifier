# Architecture

## Overview

The system has two parts that meet at saved files. Training runs
offline from the command line and writes a model file plus measured
results. The web application loads those files, serves predictions
to logged in users, and shows the measured results to admins. The
web application never trains a model and never writes to the model
or metrics files.

## Components

1. `src/preprocessing.py` cleans text. It lowercases, removes URLs
   and mentions, keeps hashtag words, removes English stop words
   while keeping negation words, and lemmatizes each remaining word
   with its part of speech.
2. `src/train.py` builds TF-IDF features with word uni-grams and
   bi-grams, trains Logistic Regression and a Linear Support Vector
   Machine on the TweetEval train split, evaluates both on the
   untouched test split, and saves the better model by macro F1
   together with `outputs/metrics.json`, a classification report
   and a confusion matrix image.
3. `src/predict.py` loads the saved pipeline once and returns the
   predicted label, its confidence, the probability of every class
   and the cleaned text the model saw.
4. `app.py` is the Flask web interface. It owns the routes, the
   session handling and the role checks.
5. `src/auth.py` owns user accounts in a local SQLite database.
6. `src/security.py` is the firewall layer. It sets security
   response headers, rate limits sensitive routes and validates
   submitted text and credentials.
7. `templates/` and `static/` hold the pages and styling. The
   design is black with a deep red accent.

## Data flow for a prediction

1. The browser sends the text with the session cookie and a CSRF
   token.
2. The firewall layer checks the token, the request size, the rate
   limit and the text itself. Empty, oversized or code-like input
   is refused with a generic message.
3. The route checks that a user is logged in. Logged out visitors
   are redirected to the login page.
4. The text is preprocessed exactly as training text was, converted
   to TF-IDF features and classified by Logistic Regression.
5. The page shows the label, the confidence, the probability of
   every class and the cleaned text. Submitted text is not stored.

## Model pipeline

The dataset is the TweetEval sentiment task with the official
split: 45,615 training tweets and 12,284 test tweets across
negative, neutral and positive labels. Features are TF-IDF over
30,000 word uni-grams and bi-grams with minimum document frequency
2 and sublinear term frequency. Both candidate models use balanced
class weights because the negative class is smaller in training.
Logistic Regression is deployed because it reached the higher macro
F1 (0.5839 against 0.5696) and because it returns per-class
probabilities. Its measured test accuracy is 0.5884. These numbers
come from `outputs/metrics.json` and are reported exactly as
measured.

## Authentication and authorization design

Accounts live in a local SQLite database created at
`instance/users.db` unless `DATABASE_PATH` points elsewhere. Each
row holds an email, a salted password hash produced by Werkzeug,
a role and a creation time. Plain passwords are never stored.
Every query uses bound parameters.

Login creates a signed session cookie holding only the user id and
a CSRF token. The cookie is HttpOnly and SameSite Lax, and it can
be marked Secure with `SESSION_COOKIE_SECURE=1` behind HTTPS. The
signing key comes from the `SECRET_KEY` environment variable. The
built in fallback value is for local development only.

There are two roles. A normal user can run predictions. An admin
can also open the admin page, the metrics endpoint and the
retraining information endpoint, and can see the confusion matrix.
The account matching the `ADMIN_EMAIL` environment variable gets
the admin role when it registers. When `ADMIN_EMAIL` is not set,
the first registered account becomes admin so a fresh local install
always has one administrator. Role checks run on the server for
every admin route, and a normal user receives a generic 403
response.

Retraining is deliberately outside the web interface. The admin
retraining endpoint reports the deployed model, the dataset sizes
and the measured scores, and explains that retraining is run
locally with `python -m src.train`.

## Configuration

1. `SECRET_KEY` signs session cookies. Set a long random value for
   any shared or deployed run.
2. `ADMIN_EMAIL` names the account that receives the admin role.
3. `DATABASE_PATH` sets the SQLite user database location.
4. `SESSION_COOKIE_SECURE` set to 1 marks the session cookie Secure.
5. `HOST` and `PORT` set the bind address. The defaults are
   127.0.0.1 and 5000.
6. `FLASK_DEBUG` set to 1 enables the Flask debugger for local
   development only.

## Testing

The pytest suite covers preprocessing, the model pipeline, the web
pages, authentication, authorization and the firewall controls.
Web tests build the app through its factory with a temporary user
database, so tests never touch the real database.
