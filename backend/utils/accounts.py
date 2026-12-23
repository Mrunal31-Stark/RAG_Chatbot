"""Persistent user accounts, roles, and login sessions (SQLite)."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import bcrypt


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "accounts.db"
SESSION_LIFETIME_SECONDS = 7 * 24 * 60 * 60

EMPLOYEE = "employee"
HR = "hr"
ROLES = (EMPLOYEE, HR)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    username TEXT NOT NULL COLLATE NOCASE REFERENCES users(username),
    expires_at REAL NOT NULL
);
"""


class UsernameTakenError(Exception):
    """Raised when registering a username that already exists."""


@dataclass(frozen=True)
class User:
    """An authenticated user."""

    username: str
    role: str

    @property
    def is_hr(self) -> bool:
        return self.role == HR


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    try:
        connection.executescript(_SCHEMA)
        with connection:
            yield connection
    finally:
        connection.close()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_user(username: str, password: str) -> User:
    """Create an employee account. Usernames are unique regardless of case."""
    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")
    try:
        with _connect() as db:
            db.execute("INSERT INTO users VALUES (?, ?, ?)", (username, password_hash, EMPLOYEE))
    except sqlite3.IntegrityError as exc:
        raise UsernameTakenError(username) from exc
    return User(username, EMPLOYEE)


def authenticate(username: str, password: str) -> User | None:
    """Return the user if the password is correct."""
    with _connect() as db:
        row = db.execute(
            "SELECT username, role, password_hash FROM users WHERE username = ?", (username,)
        ).fetchone()
    if row is None or not bcrypt.checkpw(password.encode("utf-8"), row[2].encode("ascii")):
        return None
    return User(row[0], row[1])


def create_session(user: User) -> str:
    """Start a session and return its token. Only a hash of the token is stored."""
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _connect() as db:
        db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        db.execute(
            "INSERT INTO sessions VALUES (?, ?, ?)",
            (_hash_token(token), user.username, now + SESSION_LIFETIME_SECONDS),
        )
    return token


def get_session_user(token: str) -> User | None:
    """Return the user of an active session, with their current role."""
    with _connect() as db:
        row = db.execute(
            "SELECT users.username, users.role FROM sessions JOIN users USING (username)"
            " WHERE token_hash = ? AND expires_at > ?",
            (_hash_token(token), time.time()),
        ).fetchone()
    return User(*row) if row else None


def delete_session(token: str) -> None:
    """End a session."""
    with _connect() as db:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))


def set_role(username: str, role: str) -> bool:
    """Change a user's role. Returns False if the user does not exist."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    with _connect() as db:
        cursor = db.execute("UPDATE users SET role = ? WHERE username = ?", (role, username))
        return cursor.rowcount == 1


def list_users() -> list[User]:
    """Return every account."""
    with _connect() as db:
        rows = db.execute("SELECT username, role FROM users ORDER BY username").fetchall()
    return [User(*row) for row in rows]
