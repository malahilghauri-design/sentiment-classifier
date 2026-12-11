"""Tests for the Flask web interface.

The client fixture registers and logs in a test user against a
temporary database, because the prediction page now requires login.
"""

import os

import pytest

from tests.conftest import post_form


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Sentiment Classifier" in response.data


def test_empty_submit_shows_error(client):
    response = post_form(client, "/", {"text": ""})
    assert response.status_code == 400
    assert b"Please type or paste some text first." in response.data


def test_analyse_real_text(client):
    model_path = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "models", "model.pkl")
    if not os.path.exists(model_path):
        pytest.skip("model not trained yet")
    response = post_form(
        client, "/", {"text": "I love this product, it works perfectly."})
    assert response.status_code == 200
    assert b"Prediction" in response.data
    assert any(word in response.data
               for word in [b"positive", b"neutral", b"negative"])
