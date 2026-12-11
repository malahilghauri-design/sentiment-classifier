# Product Requirements

## Problem

Short informal text carries opinion, and reading it by hand does
not scale. This product classifies a piece of text as negative,
neutral or positive, shows how confident the model is, and shows
the cleaned text the model actually saw, so the result can be
judged rather than trusted blindly. It also reports its own
measured accuracy honestly instead of presenting the model as
better than it is.

## Users

1. A registered user who wants a quick sentiment reading of a
   sentence, a review or a social media post.
2. An admin who maintains the project and needs the measured model
   results and retraining information in one place.
3. A reviewer who wants to check that the reported numbers, the
   method and the limitations match the code.

## Requirements

1. A visitor can register with an email and a password of at least
   8 characters, log in and log out. Passwords are stored only as
   salted hashes.
2. The prediction page requires login. Logged out visitors are
   redirected to the login page.
3. A logged in user can submit text up to 2000 characters and see
   the predicted label, the confidence, the probability of every
   class and the cleaned text.
4. Example sentences are offered so the interface can be tried
   without typing.
5. An admin can view the measured metrics, the confusion matrix
   and retraining information. A normal user cannot, and receives
   a generic 403 response.
6. Retraining is not available from the web interface. It is a
   local command line step, which keeps the deployed model and the
   reported metrics in step.
7. Login, registration and prediction requests are rate limited.
   Oversized requests and code-like input are refused. Error
   responses are generic and never show stack traces.
8. Submitted text is processed in memory and is not stored.

## Measured results

The deployed model is Logistic Regression over TF-IDF features,
trained on 45,615 TweetEval training tweets and evaluated on the
untouched official test split of 12,284 tweets.

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| Logistic Regression | 0.5884 | 0.5839 | 0.5865 |
| Linear SVM | 0.5745 | 0.5696 | 0.5755 |

Macro F1 is the headline metric because the class balance differs
between the train and test splits, and macro F1 treats every class
equally. Full per-class scores are in `outputs/metrics.json`.

## Limitations

1. This is a TF-IDF baseline, not a transformer model. It scores
   words rather than meaning, so sarcasm, irony and slang often
   fool it.
2. It was trained on tweets, so it works best on short informal
   English text. Long formal text and other languages are outside
   its training domain.
3. Neutral recall is the weakest score at 0.5131. Neutral tweets
   are often called negative or positive.
4. The model has no context beyond two-word phrases and cannot
   explain a label beyond the cleaned text it saw.
5. Accounts are local to one machine. There is no email
   verification, password reset or shared deployment story, and
   the rate limiter keeps its state in memory for a single
   process.
6. Possible next steps are tuning the regularization strength,
   trying character n-grams, and fine-tuning a small transformer
   on the same split for an honest comparison.
