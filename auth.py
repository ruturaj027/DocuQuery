"""Account rules: hashing, sessions, reset tokens, and access checks.

Passwords and reset links are never stored in a form that can be read back.
The database receives only hashes.
"""

import hashlib
import re
import secrets
from datetime import datetime, timedelta, timezone
from functools import wraps
from urllib.parse import urlsplit

from flask import abort, g, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import config
import db


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128
MAX_NAME_LENGTH = 80
MAX_EMAIL_LENGTH = 254


def _clean_email(email):
    return email.strip().lower() if isinstance(email, str) else ""


def _valid_display_name(name):
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    if not cleaned or len(cleaned) > MAX_NAME_LENGTH:
        return None
    if any(ord(character) < 32 for character in cleaned):
        return None
    return cleaned


def validate_password(password):
    if not isinstance(password, str):
        return "Password is required."
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
    if len(password) > MAX_PASSWORD_LENGTH:
        return f"Password must be at most {MAX_PASSWORD_LENGTH} characters."
    return None


def hash_password(password):
    # Werkzeug picks a slow hash (scrypt on current versions) and stores the salt in the hash string.
    return generate_password_hash(password)


def register_user(email, password, display_name, confirm_password):
    cleaned_email = _clean_email(email)
    cleaned_name = _valid_display_name(display_name)
    if cleaned_name is None:
        return None, "Enter a display name up to 80 characters."
    if len(cleaned_email) > MAX_EMAIL_LENGTH or not EMAIL_PATTERN.match(cleaned_email):
        return None, "Enter a valid email address."
    password_error = validate_password(password)
    if password_error:
        return None, password_error
    if password != confirm_password:
        return None, "Passwords do not match."

    user_id = db.create_user(
        cleaned_email,
        hash_password(password),
        cleaned_name,
        role="user",
    )
    if user_id is None:
        return None, "An account with that email already exists."
    ensure_user_storage(user_id)
    return db.get_user_by_id(user_id), None


def authenticate(email, password):
    cleaned_email = _clean_email(email)
    if (
        len(cleaned_email) > MAX_EMAIL_LENGTH
        or not isinstance(password, str)
        or len(password) > MAX_PASSWORD_LENGTH
    ):
        return None, "Invalid email or password."
    user = db.get_user_by_email(cleaned_email)
    # Same message for a missing user and a wrong password, so the form does not reveal which emails exist.
    if user is None or not check_password_hash(user["password_hash"], password):
        return None, "Invalid email or password."
    return user, None


def login_user(user_id):
    # Clearing the session first stops a session-fixation attack from reusing an old cookie.
    session.clear()
    session["user_id"] = user_id
    session["csrf_token"] = secrets.token_urlsafe(32)
    session.permanent = True


def logout_user():
    session.clear()


def current_user():
    user_id = session.get("user_id")
    if not isinstance(user_id, int):
        return None
    user = db.get_user_by_id(user_id)
    if user is None:
        session.clear()
        return None
    return user


def csrf_token():
    token = session.get("csrf_token")
    if not isinstance(token, str) or not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def validate_csrf():
    sent = request.form.get("csrf_token", "")
    stored = session.get("csrf_token", "")
    if not isinstance(sent, str) or not isinstance(stored, str):
        return False
    if not sent or not stored or len(sent) != len(stored):
        return False
    return secrets.compare_digest(sent, stored)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if current_user() is None:
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if user is None:
            return redirect(url_for("login", next=request.path))
        if user["role"] != "admin":
            abort(403)
        if config.ADMIN_EMAIL:
            if _clean_email(user["email"]) != _clean_email(config.ADMIN_EMAIL):
                abort(403)
        return view(*args, **kwargs)

    return wrapped


def safe_next_url(target):
    if not isinstance(target, str) or not target.startswith("/"):
        return url_for("dashboard")
    # Browsers may interpret backslashes as slashes in redirect URLs.
    if (
        target.startswith("//")
        or "\\" in target
        or any(ord(character) < 32 or ord(character) == 127 for character in target)
    ):
        return url_for("dashboard")
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or parsed.path.startswith("//"):
        return url_for("dashboard")
    return target


def ensure_user_storage(user_id):
    """Create this user's private upload folder. Reject anything that is not a real user id."""
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id < 1:
        raise ValueError("Invalid user id")
    folder = config.USER_STORAGE_DIR / str(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    # The resolved path must stay inside the storage root.
    if not folder.resolve().is_relative_to(config.USER_STORAGE_DIR.resolve()):
        raise ValueError("Invalid user storage path")
    return folder


def _token_hash(raw_token):
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def request_password_reset(email):
    """Return a one-time reset token when the email exists. Otherwise return None."""
    cleaned_email = _clean_email(email)
    if len(cleaned_email) > MAX_EMAIL_LENGTH:
        return None
    user = db.get_user_by_email(cleaned_email)
    if user is None:
        return None
    raw_token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=config.PASSWORD_RESET_MINUTES
    )
    db.create_reset_token(user["id"], _token_hash(raw_token), expires_at.isoformat())
    return raw_token


def reset_password(raw_token, password, confirm_password):
    password_error = validate_password(password)
    if password_error:
        return password_error
    if password != confirm_password:
        return "Passwords do not match."
    if not isinstance(raw_token, str) or not raw_token:
        return "This reset link is invalid or has expired."

    record = db.get_reset_token(_token_hash(raw_token))
    if record is None or record["used_at"] is not None:
        return "This reset link is invalid or has expired."
    expires_at = datetime.fromisoformat(record["expires_at"])
    if expires_at < datetime.now(timezone.utc):
        return "This reset link is invalid or has expired."

    if not db.consume_reset_token(record["id"], hash_password(password)):
        return "This reset link is invalid or has expired."
    return None


def bootstrap_admin(email=None, password=None):
    """Create the first admin from environment variables when those variables are set."""
    chosen_email = _clean_email(email if email is not None else config.ADMIN_EMAIL)
    chosen_password = config.ADMIN_PASSWORD if password is None else password
    if not chosen_email or not chosen_password:
        return None
    if validate_password(chosen_password):
        print("ADMIN_PASSWORD is too short. No admin account was created.")
        return None
    existing = db.get_user_by_email(chosen_email)
    if existing is not None:
        if existing["role"] != "admin":
            db.set_user_role(existing["id"], "admin")
        return existing["id"]
    user_id = db.create_user(
        chosen_email,
        hash_password(chosen_password),
        "Administrator",
        role="admin",
    )
    if user_id is not None:
        ensure_user_storage(user_id)
    return user_id


def load_request_user():
    g.user = current_user()
