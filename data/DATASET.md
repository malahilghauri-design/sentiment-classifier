# Dataset

## Source

TweetEval sentiment, Cardiff NLP group
https://huggingface.co/datasets/cardiffnlp/tweet_eval

The sentiment task of TweetEval is a standard benchmark for tweet
sentiment classification (Barbieri et al., 2020, "TweetEval: Unified
Benchmark and Comparative Evaluation for Tweet Classification").
The files used here are the official train and test splits, downloaded
as Parquet from the Hugging Face dataset repository on 10 Dec 2026.

## Files

- `train.parquet`: 45,615 tweets
- `test.parquet`: 12,284 tweets

## Labels

- 0 = negative
- 1 = neutral
- 2 = positive

## Class distribution

Train: negative 7,093, neutral 20,673, positive 17,849.
Test: negative 3,972, neutral 5,937, positive 2,375.

Note that the class balance differs between the official train and
test splits. The positive class is the largest in training but the
smallest in testing. This is reported honestly in the results, and it
is one reason macro F1 (which treats every class equally) is the main
metric, not accuracy alone.

## Licence

TweetEval is released for research use. The dataset files are kept in
this repository so the results can be reproduced without re-downloading.
