"""
users.py
=========
All queries that touch the users table. Every statement here uses
parameterized SQL ("?" placeholders) — user-supplied values are never
formatted directly into a SQL string, which is what prevents SQL
injection.
"""

from datetime import datetime, timedelta
from typing import Optional

from . import database, security


def get_user(username: str) -> Optional[dict]:
    """Look up a user by username. Returns a plain dict, or None."""
    conn = database.get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def is_locked(user: dict) -> bool:
    """True if this account is currently under a failed-login lockout."""
    locked_until = user.get("locked_until")
    if not locked_until:
        return False
    return datetime.now() < datetime.fromisoformat(locked_until)


def record_failed_attempt(username: str) -> None:
    """Bump the failed-attempt counter; lock the account for
    security.LOCKOUT_MINUTES once security.MAX_FAILED_ATTEMPTS is hit."""
    conn = database.get_connection()
    try:
        row = conn.execute(
            "SELECT failed_attempts FROM users WHERE username = ?", (username,)
        ).fetchone()
        if not row:
            return  # unknown username — nothing to lock, caller already gets a generic error

        attempts = row["failed_attempts"] + 1
        locked_until = None
        if attempts >= security.MAX_FAILED_ATTEMPTS:
            locked_until = (
                datetime.now() + timedelta(minutes=security.LOCKOUT_MINUTES)
            ).isoformat(timespec="seconds")

        conn.execute(
            "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE username = ?",
            (attempts, locked_until, username),
        )
        conn.commit()
    finally:
        conn.close()


def reset_failed_attempts(username: str) -> None:
    """Clear the failed-attempt counter/lockout after a successful login."""
    conn = database.get_connection()
    try:
        conn.execute(
            "UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE username = ?",
            (username,),
        )
        conn.commit()
    finally:
        conn.close()


def update_last_login(username: str) -> None:
    """Stamp last_login with the current time (called after a successful login)."""
    conn = database.get_connection()
    try:
        conn.execute(
            "UPDATE users SET last_login = ? WHERE username = ?",
            (datetime.now().isoformat(timespec="seconds"), username),
        )
        conn.commit()
    finally:
        conn.close()


def get_user_by_token(token: str) -> Optional[dict]:
    """Look up a user by their current session token. Used to restore
    a login after a full browser reload, since Streamlit's
    session_state doesn't survive one but a URL query param does."""
    if not token:
        return None
    conn = database.get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE session_token = ?", (token,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def set_session_token(username: str, token: str) -> None:
    conn = database.get_connection()
    try:
        conn.execute(
            "UPDATE users SET session_token = ? WHERE username = ?",
            (token, username),
        )
        conn.commit()
    finally:
        conn.close()


def clear_session_token(username: str) -> None:
    conn = database.get_connection()
    try:
        conn.execute(
            "UPDATE users SET session_token = NULL WHERE username = ?",
            (username,),
        )
        conn.commit()
    finally:
        conn.close()
