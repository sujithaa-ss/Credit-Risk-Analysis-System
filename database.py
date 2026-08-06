"""
database.py
=============
Owns the SQLite connection and schema for users.db. Creates the
database and table on first run and seeds the two default accounts
(Admin, Loan Officer) only if the table is empty.

users.db is stored under credit_risk_project/data/, alongside the
existing clean_loan_data.csv / prediction_history.csv — no change
to how those files are read or written.
"""

import os
import sqlite3
from datetime import datetime

from . import security

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../credit_risk_project
DB_PATH = os.path.join(_BASE, "data", "users.db")

# (full_name, username, password, role) — password is hashed before
# it ever touches the database, never stored or logged in plain text.
DEFAULT_USERS = [
    ("System Administrator", "admin", "Admin@123", "Admin"),
    ("Loan Officer", "officer", "Officer@123", "Loan Officer"),
]


def get_connection() -> sqlite3.Connection:
    """Open a fresh SQLite connection. Cheap enough to call per
    query — avoids sharing one connection across Streamlit reruns."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the users table if missing, then seed default accounts
    only the very first time (i.e. only if the table is empty)."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name       TEXT NOT NULL,
                username        TEXT NOT NULL UNIQUE,
                password_hash   TEXT NOT NULL,
                role            TEXT NOT NULL,
                created_at      TEXT NOT NULL,
                last_login      TEXT,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until    TEXT,
                session_token   TEXT
            )
            """
        )
        conn.commit()

        # Upgrade path for a users.db created before session_token existed
        # (e.g. from an earlier version of this app already in use).
        existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)")}
        if "session_token" not in existing_cols:
            conn.execute("ALTER TABLE users ADD COLUMN session_token TEXT")
            conn.commit()

        row_count = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
        if row_count == 0:
            now = datetime.now().isoformat(timespec="seconds")
            for full_name, username, password, role in DEFAULT_USERS:
                conn.execute(
                    """
                    INSERT INTO users (full_name, username, password_hash, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (full_name, username, security.hash_password(password), role, now),
                )
            conn.commit()
    finally:
        conn.close()
