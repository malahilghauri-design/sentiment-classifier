# Security

## Scope

This is a local research prototype. The controls below protect the
web interface and the local user database. They do not turn the
app into a hardened public service. Before any public deployment,
put it behind HTTPS, set a strong `SECRET_KEY`, set
`SESSION_COOKIE_SECURE=1`, and use a production WSGI server instead
of the Flask development server.

## Threat model

1. Credential guessing against the login form.
2. A normal user reaching admin data such as the full metrics.
3. Script or markup injection through the text box, aimed at other
   visitors or at the page itself.
4. SQL injection through form fields.
5. Oversized payloads exhausting memory.
6. Cross-site request forgery against logged in users.
7. Session cookie theft or tampering.
8. Information leaks through error pages.
9. Clickjacking and content type sniffing.

## Controls

1. Passwords are stored only as salted hashes from Werkzeug
   (`generate_password_hash` and `check_password_hash`). Login
   failures return one generic message that does not say whether
   the email exists.
2. All database access uses SQLite with bound parameters. User
   input is never spliced into SQL.
3. Role checks run on the server for every admin route. Normal
   users receive a generic 403 response with no metrics data.
4. Submitted text is length limited to 2000 characters, and obvious
   script, markup and SQL injection patterns are refused. Jinja
   autoescaping covers anything rendered back to the page.
5. Requests are capped at 64 KB by `MAX_CONTENT_LENGTH`.
6. Every form carries a per-session CSRF token, checked on each
   POST with a constant time comparison.
7. Login, registration and prediction requests are rate limited
   per client address with an in-memory sliding window: 10 login
   attempts, 10 registrations and 30 predictions per minute.
8. The session cookie is signed, HttpOnly and SameSite Lax. It can
   be marked Secure with `SESSION_COOKIE_SECURE=1`. The signing key
   comes from the `SECRET_KEY` environment variable, and the
   fallback value in code is documented as local development only.
9. Every response carries `X-Content-Type-Options: nosniff`,
   `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a
   restrictive `Content-Security-Policy` limited to same-origin
   resources, and a `Permissions-Policy` disabling camera,
   microphone and geolocation.
10. Error responses are generic for 400, 403, 404, 413, 429 and
    500. Stack traces and internal paths are never sent to the
    client, and debug mode is off unless `FLASK_DEBUG=1` is set
    locally.
11. The login redirect target is restricted to local paths, so the
    login page cannot be used as an open redirect.
12. Secrets stay out of the repository. `.env` files, the user
    database and model pickle files are covered by `.gitignore`.

## What is intentionally not stored

1. Plain text passwords are never stored, only salted hashes.
2. Submitted prediction text is processed in memory and discarded.
   There is no prediction history.
3. No analytics, tracking cookies or third party scripts are used.
   The only cookie is the session cookie.
4. The user database holds only an email, a password hash, a role
   and a creation time. Nothing else about a user is collected.

## Known limits

1. The rate limiter is in memory, so it resets on restart and does
   not coordinate across processes.
2. There is no email verification or password reset flow.
3. Account lockout after repeated failures is handled by rate
   limiting rather than a permanent lock, which keeps a local user
   from being locked out of their own machine.
