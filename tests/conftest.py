"""Shared fixtures. Every test app uses a temporary user database."""

import re

import pytest

from app import create_app

CSRF_RE = re.compile(rb'name="csrf_token" value="([^"]+)"')
PASSWORD = "correct horse battery"


def csrf_token(client, path="/login"):
    response = client.get(path)
    match = CSRF_RE.search(response.data)
    assert match, "no CSRF token found on " + path
    return match.group(1).decode()


def post_form(client, path, data, token_from=None):
    payload = dict(data)
    payload["csrf_token"] = csrf_token(client, token_from or path)
    return client.post(path, data=payload)


def register(client, email="user@example.com", password=PASSWORD):
    return post_form(client, "/register",
                     {"email": email, "password": password})


def login(client, email="user@example.com", password=PASSWORD):
    return post_form(client, "/login",
                     {"email": email, "password": password})


def logout(client):
    return post_form(client, "/logout", {}, token_from="/")


@pytest.fixture
def make_app(tmp_path):
    counter = {"n": 0}

    def _make(**overrides):
        counter["n"] += 1
        config = {
            "TESTING": True,
            "SECRET_KEY": "test-secret",
            "DATABASE": str(tmp_path / ("users%d.db" % counter["n"])),
        }
        config.update(overrides)
        return create_app(config)

    return _make


@pytest.fixture
def client(make_app):
    """A logged in client. The first account is the admin."""
    test_client = make_app().test_client()
    response = register(test_client)
    assert response.status_code == 302
    return test_client
