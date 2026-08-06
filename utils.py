"""
utils.py
=========
Small UI helpers for authenticated pages: the sidebar profile card
and logout button. Kept separate from login.py (which only renders
when logged OUT) and auth.py (which has no UI at all).
"""

import streamlit as st

from . import auth

_PROFILE_CSS = """
<style>
.crs-profile-card {
    background: rgba(20, 27, 45, 0.6);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin: 0.6rem 0 0.8rem 0;
}
.crs-profile-top { display: flex; align-items: center; gap: 0.6rem; }
.crs-profile-avatar {
    width: 34px; height: 34px; border-radius: 50%;
    background: linear-gradient(135deg, #2DD4BF, #1E9E8F);
    display: flex; align-items: center; justify-content: center;
    font-family: 'Space Grotesk', sans-serif; font-weight: 700;
    font-size: 0.85rem; color: #06251F; flex-shrink: 0;
}
.crs-profile-name {
    font-family: 'Space Grotesk', sans-serif; font-weight: 600;
    font-size: 0.85rem; color: #F1F5F9; line-height: 1.2;
}
.crs-profile-username {
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #8895AB;
}
.crs-profile-role {
    display: inline-block; margin-top: 0.55rem;
    background: rgba(45, 212, 191, 0.12); color: #2DD4BF;
    border: 1px solid rgba(45, 212, 191, 0.35);
    border-radius: 999px; padding: 2px 9px;
    font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; font-weight: 600;
}
.crs-profile-lastlogin {
    margin-top: 0.5rem;
    font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: #566179;
}
</style>
"""


def _initials(full_name: str) -> str:
    parts = [p for p in full_name.split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][0].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def render_profile_card() -> None:
    """Renders the profile card (icon, name, username, role, last
    login) and a working Logout button inside `with st.sidebar:`."""
    user = auth.current_user()
    if not user:
        return

    st.markdown(_PROFILE_CSS, unsafe_allow_html=True)

    last_login = user.get("last_login") or "First login"
    st.markdown(
        f"""
        <div class="crs-profile-card">
            <div class="crs-profile-top">
                <div class="crs-profile-avatar">{_initials(user['full_name'])}</div>
                <div>
                    <div class="crs-profile-name">{user['full_name']}</div>
                    <div class="crs-profile-username">@{user['username']}</div>
                </div>
            </div>
            <div class="crs-profile-role">{user['role']}</div>
            <div class="crs-profile-lastlogin">Last login: {last_login}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Log Out", use_container_width=True, key="crs_logout_btn"):
        auth.logout()
