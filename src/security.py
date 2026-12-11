"""Security firewall helpers for the web interface.

This module holds the controls that sit in front of the routes:
security response headers, an in-memory rate limiter, and strict
validation of submitted text. It uses only the standard library.
"""

import re
import threading
import time
from collections import defaultdict, deque

MAX_TEXT_LENGTH = 2000

# Obvious script and injection patterns. Normal sentences, including
# apostrophes and quoted words, do not match these.
_BLOCKED_PATTERNS = [
    re.compile(r"<\s*script\b", re.IGNORECASE),
    re.compile(r"<\s*(iframe|object|embed|form)\b", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
    re.compile(r"\bon\w+\s*=", re.IGNORECASE),
    re.compile(r"\bunion\s+(all\s+)?select\b", re.IGNORECASE),
    re.compile(r"\b(drop|alter|truncate)\s+table\b", re.IGNORECASE),
    re.compile(r"\b(insert\s+into|delete\s+from)\b", re.IGNORECASE),
    re.compile(r"'\s*or\s+'?\d+'?\s*=\s*'?\d+", re.IGNORECASE),
    re.compile(r";\s*(drop|delete|update|insert)\b", re.IGNORECASE),
]

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_text(text):
    """Return an error message if text is unusable, else None."""
    if text is None or not str(text).strip():
        return "Please type or paste some text first."
    if len(text) > MAX_TEXT_LENGTH:
        return "That text is too long. Please keep it under 2000 characters."
    for pattern in _BLOCKED_PATTERNS:
        if pattern.search(text):
            return "That text could not be processed. Please remove any code or markup and try again."
    return None


def validate_credentials(email, password):
    """Return an error message if the credentials are malformed."""
    if not email or len(email) > 254 or not EMAIL_RE.match(email):
        return "Please enter a valid email address."
    if not password or len(password) < 8:
        return "Please choose a password of at least 8 characters."
    if len(password) > 128:
        return "That password is too long."
    return None


class RateLimiter:
    """Simple sliding window limiter keyed by client and bucket.

    State lives in memory, so it suits a single local process. A
    multi-process deployment would need a shared store instead.
    """

    def __init__(self):
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key, limit, window_seconds=60):
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and hits[0] <= now - window_seconds:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True

    def reset(self):
        with self._lock:
            self._hits.clear()


def add_security_headers(response):
    """Attach defensive headers to every response."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self'; style-src 'self'; "
        "script-src 'self'; frame-ancestors 'none'; base-uri 'self'; "
        "form-action 'self'",
    )
    response.headers.setdefault(
        "Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response
