"""
login.py
=========
Renders the login screen. Pure UI + calling auth.attempt_login() —
no direct database or bcrypt calls live here.

Colors intentionally match the existing dashboard theme so the login
screen doesn't look like a bolted-on separate app:
  background #0B1120 | card #141B2D | border #24304A
  accent teal #2DD4BF | error #EF4444 | success #34D399
"""

import time
import streamlit as st

from . import auth

_LOGIN_CSS = """
<style>
.stApp {
    background:
    radial-gradient(circle at 15% 20%, rgba(45, 212, 191, 0.12), transparent 42%),
    radial-gradient(circle at 85% 80%, rgba(59, 92, 201, 0.16), transparent 48%),
    #0B1120;
}
[data-testid="stSidebar"] { display: none; }
.crs-login-shell {
    max-width: 420px;
    margin: 3.5rem auto 0 auto;
}
.crs-login-brand {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1.6rem;
}
.crs-login-logo {
    width: 56px; height: 56px;
    border-radius: 14px;
    background: linear-gradient(135deg, #2DD4BF, #1E9E8F);
    display: flex; align-items: center; justify-content: center;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700; font-size: 1.4rem; color: #06251F;
    box-shadow: 0 8px 24px rgba(45, 212, 191, 0.35);
}
.crs-login-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700; font-size: 1.35rem; color: #F1F5F9;
    text-align: center;
}
.crs-login-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem; color: #8895AB;
    text-align: center;
}
.crs-login-card {
    background: rgba(20, 27, 45, 0.55);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 2rem 2rem 1.4rem 2rem;
    box-shadow: 0 20px 60px rgba(0,0,0,0.35);
    animation: crsFadeIn 0.45s ease;
}
@keyframes crsFadeIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
.crs-login-card .stTextInput input {
    background: rgba(11, 17, 32, 0.6) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #E5E9F0 !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.crs-login-card .stTextInput input:focus {
    border-color: #2DD4BF !important;
    box-shadow: 0 0 0 3px rgba(45, 212, 191, 0.18) !important;
}
.crs-login-card .stButton button,
.crs-login-card [data-testid="stFormSubmitButton"] button {
    width: 100%;
    background: linear-gradient(135deg, #2DD4BF, #1E9E8F) !important;
    color: #06251F !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 0 !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.crs-login-card .stButton button:hover,
.crs-login-card [data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(45, 212, 191, 0.3);
}
.crs-login-footnote {
    text-align: center; margin-top: 1.1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; color: #566179;
}
.crs-demo-creds {
    margin-top: 1rem;
    background: rgba(45, 212, 191, 0.06);
    border: 1px dashed rgba(45, 212, 191, 0.3);
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #97A3B8;
    line-height: 1.6;
}
</style>
"""


def render() -> None:
    """Draw the full login page. Caller is responsible for st.stop()
    right after this so no protected content renders underneath it."""
    st.markdown(_LOGIN_CSS, unsafe_allow_html=True)

    st.markdown('<div class="crs-login-shell">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="crs-login-brand">
            <div class="crs-login-logo">CR</div>
            <div class="crs-login-title">Credit Risk Analysis System</div>
            <div class="crs-login-sub">Sign in to access the banking suite</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="crs-login-card">', unsafe_allow_html=True)

    with st.form("crs_login_form", clear_on_submit=False):
        username = st.text_input("Username", placeholder="e.g. admin")
        # Streamlit's built-in password input already ships a show/hide
        # (eye) icon inside the field — no extra widget needed for that.
        password = st.text_input("Password", type="password", placeholder="Enter your password")
        remember_me = st.checkbox("Remember me on this device")
        submitted = st.form_submit_button("Log In")

    if submitted:
        placeholder = st.empty()
        with placeholder.container():
            with st.spinner("Verifying credentials..."):
                time.sleep(0.5)  # deliberate — makes the check feel real, not instant/fake
                success, message = auth.attempt_login(username, password)

        if success:
            # "Remember me" doesn't extend the session lifetime beyond this
            # browser tab (Streamlit has no persistent auth cookie out of
            # the box) — it's recorded for UX parity with a real banking
            # app's login form, not wired to a longer session yet.
            st.session_state["_crs_remember_me"] = remember_me
            placeholder.success(message)
            time.sleep(0.4)
            st.rerun()
        else:
            placeholder.error(message)

    st.markdown(
        """
        <div class="crs-demo-creds">
        Demo accounts (capstone/portfolio use only — change before any real deployment):<br>
        Admin &nbsp;→&nbsp; admin / Admin@123<br>
        Loan Officer &nbsp;→&nbsp; officer / Officer@123
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)  # /crs-login-card
    st.markdown(
        '<div class="crs-login-footnote">Credit Risk Analysis System · Secured Access</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)  # /crs-login-shell
