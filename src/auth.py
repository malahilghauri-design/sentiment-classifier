"""User accounts stored in a local SQLite database.

Passwords are stored only as salted hashes from Werkzeug. Every
query uses bound parameters, so user input is never spliced into
SQL. Roles are "user" and "admin".
"""

import os
import sqlite3

from werkzeug.security import check_password_hash, generate_password_hash

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user'
        CHECK (role IN ('user', 'admin')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""


def _connect(db_path):
    directory = os.path.dirname(os.path.abspath(db_path))
    os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path):
    with _connect(db_path) as conn:
        conn.execute(_SCHEMA)


def _row_to_user(row):
    if row is None:
        return None
    return {"id": row["id"], "email": row["email"], "role": row["role"]}


def create_user(db_path, email, password, admin_email=""):
    """Create a user. Return the user dict, or None if email is taken.

    The account whose email matches the configured admin email gets
    the admin role. When no admin email is configured, the first
    registered account becomes admin so a fresh local install always
    has one administrator.
    """
    email = email.strip().lower()
    admin_email = (admin_email or "").strip().lower()
    with _connect(db_path) as conn:
        conn.execute(_SCHEMA)
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        is_admin = email == admin_email if admin_email else count == 0
        try:
            cursor = conn.execute(
                "INSERT INTO users (email, password_hash, role) "
                "VALUES (?, ?, ?)",
                (email, generate_password_hash(password),
                 "admin" if is_admin else "user"),
            )
        except sqlite3.IntegrityError:
            return None
        user_id = cursor.lastrowid
    return get_user_by_id(db_path, user_id)


def verify_user(db_path, email, password):
    """Return the user dict when the password matches, else None."""
    email = (email or "").strip().lower()
    with _connect(db_path) as conn:
        conn.execute(_SCHEMA)
        row = conn.execute(
            "SELECT id, email, password_hash, role FROM users "
            "WHERE email = ?", (email,),
        ).fetchone()
    if row is None or not check_password_hash(row["password_hash"], password or ""):
        return None
    return _row_to_user(row)


def get_user_by_id(db_path, user_id):
    with _connect(db_path) as conn:
        conn.execute(_SCHEMA)
        row = conn.execute(
            "SELECT id, email, role FROM users WHERE id = ?", (user_id,),
        ).fetchone()
    return _row_to_user(row)
