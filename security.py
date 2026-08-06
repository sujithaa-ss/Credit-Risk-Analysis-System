"""
security.py
=============
Password hashing/verification only. No Streamlit, no database, no
knowledge of "users" as a concept — just bytes in, bcrypt out. Kept
tiny and dependency-light on purpose so it's easy to audit.
"""

import bcrypt

# Brute-force protection tuning. Used by users.py, not enforced here.
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_MINUTES = 15


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password with bcrypt (unique salt per call).
    Returns a UTF-8 string that's safe to store in SQLite as TEXT."""
    hashed = bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Check a plaintext password against a stored bcrypt hash.
    Never raises on malformed input — just returns False."""
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False
