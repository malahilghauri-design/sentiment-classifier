"""Text preprocessing for the sentiment classifier.

Steps, in order:
1. Lowercase the text.
2. Remove URLs and @mentions (they carry no sentiment).
3. Keep hashtag words, drop the '#' symbol.
4. Keep letters and spaces only.
5. Remove English stop words, except negation words. Negation
   changes sentiment ("not good" is not "good"), so not, no, nor,
   never and n't are always kept.
6. Lemmatize each token with its part of speech, so "running",
   "loved" and "cars" become "run", "love" and "car".
"""

import os
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Use the bundled NLTK data folder when it exists (this machine),
# otherwise fall back to the standard NLTK data locations.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BUNDLED_DATA = os.path.join(_PROJECT_ROOT, "nltk_data")
if os.path.isdir(_BUNDLED_DATA) and _BUNDLED_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _BUNDLED_DATA)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_NON_LETTER_RE = re.compile(r"[^a-z\s]")

# Negation words are kept on purpose. Removing them would flip
# the meaning of sentences such as "not good" or "never again".
_NEGATIONS = {"not", "no", "nor", "never", "n't", "cannot", "cant"}
_STOP_WORDS = set(stopwords.words("english")) - _NEGATIONS

_LEMMATIZER = WordNetLemmatizer()


def _wordnet_pos(tag):
    """Map a Penn Treebank tag to a WordNet part of speech."""
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("R"):
        return "r"
    return "n"


def clean_text(text):
    """Lowercase and strip URLs, mentions and non-letters."""
    if text is None:
        return ""
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = _NON_LETTER_RE.sub(" ", text)
    return " ".join(text.split())


def tokenize(text):
    """Split cleaned text into words."""
    return clean_text(text).split()


def remove_stopwords(tokens):
    """Drop stop words, keeping negations."""
    return [t for t in tokens if t not in _STOP_WORDS]


def lemmatize(tokens):
    """Lemmatize each token using its part of speech."""
    if not tokens:
        return []
    tagged = nltk.pos_tag(tokens)
    return [_LEMMATIZER.lemmatize(word, _wordnet_pos(tag))
            for word, tag in tagged]


def preprocess_text(text):
    """Full pipeline: clean, remove stop words, lemmatize.

    Returns a single space-joined string, ready for TF-IDF.
    An empty or unusable input returns an empty string.
    """
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return " ".join(tokens)


def preprocess_batch(texts):
    """Preprocess a list of texts. Returns a list of strings."""
    return [preprocess_text(t) for t in texts]
