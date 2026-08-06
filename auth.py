"""
auth.py
========
The only module dashboard/app.py talks to directly. Wraps database +
security + users into a small session/login/role API:

    auth.init()                 -> call once near the top of app.py
    auth.is_authenticated()     -> bool
    auth.attempt_login(u, p)    -> (success: bool, message: str)
    auth.logout()               -> clears session, reruns to login
    auth.allowed_pages()        -> set of page keys this role may see
    auth.current_user()         -> dict of the logged-in user's session info
    auth.token_query_param()    -> "&auth=<token>" to append to nav links

Session state (not the database) is what Streamlit checks on every
partial rerun, but the sidebar's navigation links are real <a href>
tags — clicking one is a full browser page load, which starts a brand
new Streamlit session with empty session_state. To survive that, a
random session token is generated at login, stored against the user
row in the database, AND carried in the page's URL query string
(alongside the existing ?page=&collapsed= params). On every run,
init() checks for that token in the URL and — if it matches a user in
the database — quietly restores the login into the new session_state,
instead of forcing the user back through the login form.
"""

import secrets

import streamlit as st

import database
import security
import users as user_store

# ---------------------------------------------------------------------
# Role -> allowed page-keys. Keys match NAV_ITEMS / VALID_PAGES in
# dashboard/app.py exactly, so this is the single source of truth for
# role-based access.
#
# Note: the spec's "Customer Data" page doesn't exist as a separate
# page in the current app (the closest equivalent is the existing
# Portfolio Dashboard, which shows customer-level records), so it's
# mapped there for both roles below.
# ---------------------------------------------------------------------
ROLE_PAGES = {
    "Admin": {"dashboard", "score", "portfolio", "batch", "history", "performance", "settings"},
    "Loan Officer": {"dashboard", "score", "portfolio", "history"},
}

_SESSION_KEYS = ("auth_logged_in", "auth_username", "auth_full_name", "auth_role", "auth_last_login", "auth_token")


def init() -> None:
    """Ensure the users database exists, then — if this session isn't
    already logged in — try to restore login from a ?auth= token in
    the URL (the "survive a full page reload" path). Safe to call on
    every rerun."""
    database.init_db()
    if "auth_logged_in" not in st.session_state:
        st.session_state.auth_logged_in = False

    if not st.session_state.auth_logged_in:
        token = st.query_params.get("auth")
        if token:
            user = user_store.get_user_by_token(token)
            if user:
                _populate_session(user, token, previous_login=user["last_login"])


def _populate_session(user: dict, token: str, previous_login) -> None:
    st.session_state.auth_logged_in = True
    st.session_state.auth_username = user["username"]
    st.session_state.auth_full_name = user["full_name"]
    st.session_state.auth_role = user["role"]
    st.session_state.auth_last_login = previous_login
    st.session_state.auth_token = token


def is_authenticated() -> bool:
    return bool(st.session_state.get("auth_logged_in", False))


def current_user() -> dict:
    """Session-state snapshot of the logged-in user (empty dict if none)."""
    if not is_authenticated():
        return {}
    return {
        "username": st.session_state.get("auth_username", ""),
        "full_name": st.session_state.get("auth_full_name", ""),
        "role": st.session_state.get("auth_role", ""),
        "last_login": st.session_state.get("auth_last_login"),
    }


def allowed_pages() -> set:
    """Page keys the current session's role is allowed to view."""
    role = st.session_state.get("auth_role", "")
    return ROLE_PAGES.get(role, set())


def token_query_param() -> str:
    """"&auth=<token>" to append to sidebar nav hrefs so a full page
    reload (clicking a nav link) doesn't lose the login. Empty string
    if not logged in."""
    token = st.session_state.get("auth_token")
    return f"&auth={token}" if token else ""


def attempt_login(username: str, password: str) -> tuple[bool, str]:
    """Validate credentials and, on success, populate session state
    plus set a query param, so both re-runs and full page reloads
    (nav-link clicks) keep the user logged in. Returns (success,
    user-facing message) — the message never reveals whether the
    failure was a bad username or bad password."""
    username = (username or "").strip()
    if not username or not password:
        return False, "Please enter both username and password."

    user = user_store.get_user(username)
    if not user:
        return False, "Invalid username or password."

    if user_store.is_locked(user):
        return False, (
            "This account is temporarily locked after too many failed attempts. "
            "Please try again in a few minutes."
        )

    if not security.verify_password(password, user["password_hash"]):
        user_store.record_failed_attempt(username)
        return False, "Invalid username or password."

    # --- success ---
    user_store.reset_failed_attempts(username)
    previous_login = user["last_login"]  # shown in the sidebar as "last login"
    user_store.update_last_login(username)

    token = secrets.token_urlsafe(24)
    user_store.set_session_token(username, token)
    _populate_session(user, token, previous_login)
    st.query_params["auth"] = token

    return True, f"Welcome back, {user['full_name']}."


def logout() -> None:
    """Clear all auth session state, invalidate the token server-side,
    strip it from the URL, and rerun. Because page content is gated by
    is_authenticated() on every run — and the token no longer matches
    anything in the database — this also prevents back-navigation into
    protected pages."""
    username = st.session_state.get("auth_username")
    if username:
        user_store.clear_session_token(username)

    for key in _SESSION_KEYS:
        st.session_state.pop(key, None)
    st.session_state.auth_logged_in = False

    if "auth" in st.query_params:
        del st.query_params["auth"]

    st.rerun()


def require_page(page_key: str) -> bool:
    """True if the current session's role may view page_key."""
    return page_key in allowed_pages()
