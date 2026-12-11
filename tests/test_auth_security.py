"""Tests for authentication, authorization and the security firewall."""

import sqlite3

from tests.conftest import PASSWORD, login, logout, post_form, register


def test_prediction_page_requires_login(make_app):
    client = make_app().test_client()
    response = client.get("/")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]
    response = post_form(client, "/", {"text": "I love this"},
                        token_from="/login")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_register_logs_in_and_hashes_password(make_app):
    app = make_app()
    client = app.test_client()
    response = register(client)
    assert response.status_code == 302
    assert client.get("/").status_code == 200
    conn = sqlite3.connect(app.config["DATABASE"])
    stored = conn.execute(
        "SELECT password_hash, role FROM users WHERE email = ?",
        ("user@example.com",)).fetchone()
    conn.close()
    assert stored[0] != PASSWORD
    assert PASSWORD not in stored[0]
    assert stored[1] == "admin"  # first account, no ADMIN_EMAIL set


def test_register_rejects_weak_password_and_duplicate(make_app):
    client = make_app().test_client()
    assert register(client, password="short").status_code == 400
    assert register(client).status_code == 302
    logout(client)
    response = register(client)
    assert response.status_code == 400
    assert b"could not be created" in response.data


def test_login_wrong_password_then_correct(make_app):
    client = make_app().test_client()
    register(client)
    logout(client)
    response = login(client, password="wrong password here")
    assert response.status_code == 401
    assert b"Invalid email or password." in response.data
    assert login(client).status_code == 302
    assert client.get("/").status_code == 200


def test_logout_protects_page_again(client):
    assert logout(client).status_code == 302
    response = client.get("/")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_normal_user_blocked_from_admin_routes(make_app):
    client = make_app().test_client()
    register(client, email="admin@example.com")
    logout(client)
    register(client, email="plain@example.com")
    assert client.get("/").status_code == 200
    for path in ["/admin", "/admin/metrics",
                 "/admin/retraining-info", "/confusion-matrix.png"]:
        response = client.get(path)
        assert response.status_code == 403, path
        assert b"0.5884" not in response.data
        assert b"Traceback" not in response.data


def test_admin_can_view_metrics_and_retraining_info(client):
    assert client.get("/admin").status_code == 200
    metrics = client.get("/admin/metrics").get_json()
    deployed = metrics["models"][metrics["deployed_model"]]
    assert deployed["accuracy"] == 0.5884
    assert deployed["macro_f1"] == 0.5839
    assert metrics["train_rows"] == 45615
    assert metrics["test_rows"] == 12284
    info = client.get("/admin/retraining-info").get_json()
    assert info["accuracy"] == 0.5884
    assert "not run from the web interface" in info["retraining"]


def test_admin_email_config_decides_admin_role(make_app):
    client = make_app(ADMIN_EMAIL="boss@example.com").test_client()
    register(client, email="first@example.com")
    assert client.get("/admin/metrics").status_code == 403
    logout(client)
    register(client, email="boss@example.com")
    assert client.get("/admin/metrics").status_code == 200


def test_security_headers_present(make_app):
    client = make_app().test_client()
    for path in ["/login", "/health"]:
        headers = client.get(path).headers
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["X-Frame-Options"] == "DENY"
        assert headers["Referrer-Policy"] == "no-referrer"
        assert "default-src 'self'" in headers["Content-Security-Policy"]


def test_health_is_public(make_app):
    client = make_app().test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_login_rate_limit_triggers(make_app):
    limits = {"login": 3, "register": 10, "predict": 30}
    client = make_app(RATE_LIMITS=limits).test_client()
    register(client)
    logout(client)
    for _ in range(3):
        assert login(client, password="wrong password").status_code == 401
    response = login(client, password="wrong password")
    assert response.status_code == 429
    assert b"Too many requests" in response.data


def test_prediction_rate_limit_triggers(make_app):
    limits = {"login": 10, "register": 10, "predict": 2}
    client = make_app(RATE_LIMITS=limits).test_client()
    register(client)
    for _ in range(2):
        assert post_form(client, "/", {"text": ""}).status_code == 400
    assert post_form(client, "/", {"text": ""}).status_code == 429


def test_oversized_and_script_input_rejected(client):
    response = post_form(client, "/", {"text": "a " * 1100})
    assert response.status_code == 400
    assert b"too long" in response.data
    for payload in ["<script>alert(1)</script> hello",
                    "click javascript:alert(1) now",
                    "x' OR '1'='1",
                    "hello; DROP TABLE users"]:
        response = post_form(client, "/", {"text": payload})
        assert response.status_code == 400, payload
        assert b"<script>alert" not in response.data


def test_oversized_payload_rejected(client):
    response = post_form(client, "/", {"text": "a" * 70000})
    assert response.status_code == 413
    assert b"too large" in response.data
    assert b"Traceback" not in response.data


def test_generic_errors_and_csrf(make_app):
    client = make_app().test_client()
    response = client.get("/no-such-page")
    assert response.status_code == 404
    assert b"was not found" in response.data
    assert b"Traceback" not in response.data
    # A POST without the CSRF token is refused with a generic error.
    response = client.post("/login", data={
        "email": "user@example.com", "password": PASSWORD})
    assert response.status_code == 400
    assert b"could not be processed" in response.data
