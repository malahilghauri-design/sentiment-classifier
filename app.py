"""Web interface for the sentiment classifier.

Run:  python app.py
Then open http://127.0.0.1:5000 in a browser.

Visitors register and log in before running predictions. Normal
users can analyse text. Admin users can also view the measured
model metrics and retraining information. See SECURITY.md for the
controls in front of these routes and ARCHITECTURE.md for the
design.

Configuration comes from environment variables. SECRET_KEY signs
the session cookie and must be set to a long random value outside
local development. ADMIN_EMAIL names the account that receives the
admin role. When ADMIN_EMAIL is not set, the first registered
account becomes admin. DATABASE_PATH sets where the local SQLite
user database lives.
"""

import json
import os
import secrets
from functools import wraps

from flask import (Flask, abort, g, jsonify, redirect, render_template,
                   request, send_file, session, url_for)

from src import auth
from src.predict import predict
from src.security import (RateLimiter, add_security_headers,
                          validate_credentials, validate_text)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
METRICS_PATH = os.path.join(PROJECT_ROOT, "outputs", "metrics.json")
MATRIX_PATH = os.path.join(PROJECT_ROOT, "outputs", "confusion_matrix.png")

EXAMPLES = [
    "I absolutely love this phone, the battery lasts all day and the camera is amazing.",
    "The delivery was late and the food arrived cold. Very disappointing experience.",
    "The meeting has been moved to Thursday at 3 pm in the main hall.",
]

GENERIC_ERROR = "Something went wrong. Please try again."


def load_metrics():
    """Read the saved evaluation results, if training has run."""
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


def create_app(config=None):
    app = Flask(__name__)
    app.config.update(
        # Local development fallback only. Set SECRET_KEY in the
        # environment for any shared or deployed run.
        SECRET_KEY=os.environ.get("SECRET_KEY", "local-development-only"),
        DATABASE=os.environ.get(
            "DATABASE_PATH",
            os.path.join(PROJECT_ROOT, "instance", "users.db")),
        ADMIN_EMAIL=os.environ.get("ADMIN_EMAIL", ""),
        MAX_CONTENT_LENGTH=64 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE") == "1",
        RATE_LIMITS={"login": 10, "register": 10, "predict": 30},
    )
    if config:
        app.config.update(config)
    app.extensions["rate_limiter"] = RateLimiter()
    auth.init_db(app.config["DATABASE"])

    @app.before_request
    def load_user_and_check_csrf():
        user_id = session.get("user_id")
        g.user = (auth.get_user_by_id(app.config["DATABASE"], user_id)
                  if user_id else None)
        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_hex(32)
        if request.method == "POST":
            sent = (request.form.get("csrf_token")
                    or request.headers.get("X-CSRF-Token", ""))
            if not secrets.compare_digest(sent, session["csrf_token"]):
                abort(400)

    @app.after_request
    def secure(response):
        return add_security_headers(response)

    @app.context_processor
    def inject_globals():
        return {"current_user": g.get("user"),
                "csrf_token": session.get("csrf_token", "")}

    def rate_limited(bucket):
        limit = app.config["RATE_LIMITS"][bucket]
        key = (bucket, request.remote_addr or "unknown")
        return not app.extensions["rate_limiter"].allow(key, limit)

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                return redirect(url_for("login", next=request.path))
            return view(*args, **kwargs)
        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                return redirect(url_for("login", next=request.path))
            if g.user["role"] != "admin":
                abort(403)
            return view(*args, **kwargs)
        return wrapped

    def safe_next(value):
        # Only local paths, so the login page cannot be used as an
        # open redirect to another site.
        if value and value.startswith("/") and not value.startswith("//"):
            return value
        return url_for("index")

    @app.route("/health")
    def health():
        return jsonify(status="ok")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        error = None
        if request.method == "POST":
            if rate_limited("register"):
                abort(429)
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            error = validate_credentials(email, password)
            if error is None:
                user = auth.create_user(
                    app.config["DATABASE"], email, password,
                    app.config["ADMIN_EMAIL"])
                if user is None:
                    error = ("That account could not be created. "
                             "Please try logging in instead.")
                else:
                    session.clear()
                    session["user_id"] = user["id"]
                    session["csrf_token"] = secrets.token_hex(32)
                    return redirect(url_for("index"))
            return render_template("register.html", error=error), 400
        return render_template("register.html", error=error)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        error = None
        if request.method == "POST":
            if rate_limited("login"):
                abort(429)
            user = auth.verify_user(
                app.config["DATABASE"],
                request.form.get("email", ""),
                request.form.get("password", ""))
            if user is None:
                error = "Invalid email or password."
                return render_template("login.html", error=error), 401
            session.clear()
            session["user_id"] = user["id"]
            session["csrf_token"] = secrets.token_hex(32)
            return redirect(safe_next(request.args.get("next")))
        return render_template("login.html", error=error)

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/", methods=["GET", "POST"])
    @login_required
    def index():
        result = None
        text = ""
        error = None
        status = 200
        if request.method == "POST":
            if rate_limited("predict"):
                abort(429)
            text = request.form.get("text", "").strip()
            error = validate_text(text)
            if error is not None:
                status = 400
            else:
                result = predict(text)
                if result is None:
                    error = ("Nothing was left after cleaning that text. "
                             "Please try a longer sentence.")
        is_admin = g.user["role"] == "admin"
        return render_template(
            "index.html",
            result=result,
            text=text,
            error=error,
            examples=EXAMPLES,
            metrics=load_metrics() if is_admin else None,
            show_metrics=is_admin,
            matrix_exists=os.path.exists(MATRIX_PATH),
        ), status

    @app.route("/admin")
    @admin_required
    def admin_page():
        return render_template("admin.html", metrics=load_metrics())

    @app.route("/admin/metrics")
    @admin_required
    def admin_metrics():
        metrics = load_metrics()
        if metrics is None:
            abort(404)
        return jsonify(metrics)

    @app.route("/admin/retraining-info")
    @admin_required
    def admin_retraining_info():
        metrics = load_metrics() or {}
        deployed = metrics.get("models", {}).get(
            metrics.get("deployed_model", ""), {})
        return jsonify(
            deployed_model=metrics.get("deployed_model"),
            dataset=metrics.get("dataset"),
            train_rows=metrics.get("train_rows"),
            test_rows=metrics.get("test_rows"),
            accuracy=deployed.get("accuracy"),
            macro_f1=deployed.get("macro_f1"),
            retraining="Retraining is not run from the web interface. "
                       "Run python -m src.train locally, then restart "
                       "the app so the new model and metrics load.",
        )

    @app.route("/confusion-matrix.png")
    @admin_required
    def confusion_matrix_image():
        if not os.path.exists(MATRIX_PATH):
            abort(404)
        return send_file(MATRIX_PATH, mimetype="image/png")

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    @app.errorhandler(429)
    @app.errorhandler(500)
    def generic_error(error):
        # Never leak stack traces or internal detail to the client.
        messages = {
            400: "That request could not be processed.",
            403: "You do not have access to that page.",
            404: "That page was not found.",
            413: "That request was too large.",
            429: "Too many requests. Please wait a minute and try again.",
            500: GENERIC_ERROR,
        }
        message = messages.get(error.code, GENERIC_ERROR)
        if request.path.startswith("/admin") or request.path == "/health":
            return jsonify(error=message), error.code
        return render_template("error.html", message=message), error.code

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
