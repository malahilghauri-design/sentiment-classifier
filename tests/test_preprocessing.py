"""Tests for text preprocessing."""

from src.preprocessing import (clean_text, lemmatize, preprocess_text,
                               remove_stopwords)


def test_clean_text_removes_urls_and_mentions():
    text = clean_text("Check this out https://example.com @user, it is GREAT!")
    assert "http" not in text
    assert "@user" not in text
    assert text == text.lower()
    assert "great" in text


def test_clean_text_keeps_hashtag_words():
    assert "happy" in clean_text("Feeling #happy today")


def test_stopwords_removed_but_negation_kept():
    tokens = remove_stopwords(["this", "is", "not", "good", "the"])
    assert "this" not in tokens
    assert "the" not in tokens
    assert "not" in tokens
    assert "good" in tokens


def test_lemmatize_reduces_words():
    result = lemmatize(["cars", "loved", "running"])
    assert result == ["car", "love", "run"]


def test_preprocess_text_end_to_end():
    out = preprocess_text("I am NOT loving these running cars!! https://x.com")
    assert isinstance(out, str)
    assert "not" in out
    assert "love" in out
    assert "http" not in out


def test_preprocess_empty_input():
    assert preprocess_text("") == ""
    assert preprocess_text(None) == ""
    assert preprocess_text("   ") == ""
