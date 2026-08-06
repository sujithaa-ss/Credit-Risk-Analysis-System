"""
app.py  -->  MODULE 4 + 5: Risk Score Dashboard & Recommendation System
==========================================================================
Run this with:   streamlit run app.py
(from inside the dashboard/ folder, after installing requirements.txt)

What it does:
  - Tab 1: Score a single new applicant (fill a form -> get risk score + recommendation)
  - Tab 2: Explore the overall customer dataset (income, loans, defaults, risk trends)
  - Tab 3: Batch scoring - upload a CSV of applicants and download results
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import math
from datetime import datetime

sns.set_style("darkgrid")
plt.rcParams.update({
    "figure.facecolor": "#141B2D", "axes.facecolor": "#141B2D",
    "axes.edgecolor": "#24304A", "axes.labelcolor": "#E5E9F0",
    "text.color": "#E5E9F0", "xtick.color": "#8895AB", "ytick.color": "#8895AB",
    "grid.color": "#24304A", "font.family": "sans-serif",
})
RISK_PALETTE = ["#34D399", "#EF4444"]

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "best_model.pkl")
DATA_PATH = os.path.join(BASE, "data", "clean_loan_data.csv")
HISTORY_PATH = os.path.join(BASE, "data", "prediction_history.csv")
HISTORY_COLUMNS = [
    "Customer Name", "Age", "Credit Score", "Loan Amount",
    "Default Probability", "Risk Category", "Recommendation", "Date Time",
]

st.set_page_config(page_title="Credit Risk Analysis System", page_icon=None, layout="wide")

# ---------------------------------------------------------------------
# THEME: dark navy "risk terminal" identity
#   Background #0B1120 | Card #141B2D | Border #24304A
#   Accent teal #2DD4BF | Low #34D399 | Medium #F5A623 | High #EF4444
#   Display: Space Grotesk | Body: Inter | Data: JetBrains Mono
# ---------------------------------------------------------------------
st.markdown("""
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
background:
radial-gradient(circle at 12% 18%, rgba(45, 212, 191, 0.13), transparent 42%),
radial-gradient(circle at 88% 78%, rgba(59, 92, 201, 0.16), transparent 48%),
repeating-linear-gradient(0deg, rgba(255,255,255,0.012) 0px, rgba(255,255,255,0.012) 1px, transparent 1px, transparent 42px),
repeating-linear-gradient(90deg, rgba(255,255,255,0.012) 0px, rgba(255,255,255,0.012) 1px, transparent 1px, transparent 42px),
#0B1120;
background-attachment: fixed;
color: #E5E9F0;
}
/* Header block — glass toolbar */
.crs-header-wrap {
background: rgba(20, 27, 45, 0.45);
backdrop-filter: blur(18px) saturate(150%);
-webkit-backdrop-filter: blur(18px) saturate(150%);
border: 1px solid rgba(255,255,255,0.08);
border-radius: 16px;
padding: 1.75rem 2rem;
margin: 1.5rem 0 1.75rem 0;
box-shadow: 0 8px 32px rgba(0,0,0,0.28);
}
.crs-eyebrow {
font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.16em;
color: #2DD4BF; text-transform: uppercase; margin-bottom: 0.4rem;
}
.crs-title {
font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 2.3rem;
color: #F1F5F9; margin: 0; line-height: 1.1;
}
.crs-subtitle { font-size: 0.95rem; color: #97A3B8; margin-top: 0.5rem; }
/* Section headers */
h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #F1F5F9 !important; }
/* Tabs — glass strip */
.stTabs [data-baseweb="tab-list"] {
gap: 4px; background: rgba(20, 27, 45, 0.4); backdrop-filter: blur(14px);
-webkit-backdrop-filter: blur(14px); border: 1px solid rgba(255,255,255,0.07);
border-radius: 12px; padding: 6px 10px 0 10px;
}
.stTabs [data-baseweb="tab"] {
font-family: 'Space Grotesk', sans-serif; font-weight: 600; color: #97A3B8;
background: transparent; padding: 10px 6px;
}
.stTabs [aria-selected="true"] { color: #2DD4BF !important; border-bottom: 2px solid #2DD4BF !important; }
/* Inputs — glass chips */
.stSelectbox div[data-baseweb="select"] > div, .stNumberInput input {
background-color: rgba(20, 27, 45, 0.5) !important;
backdrop-filter: blur(10px) saturate(140%); -webkit-backdrop-filter: blur(10px) saturate(140%);
border: 1px solid rgba(255,255,255,0.09) !important;
color: #E5E9F0 !important; border-radius: 8px !important; font-family: 'JetBrains Mono', monospace;
}
.stSlider [data-baseweb="slider"] > div > div { background: rgba(255,255,255,0.1) !important; }
.stSlider [role="slider"] { background-color: #2DD4BF !important; border-color: #2DD4BF !important; }
/* Primary button */
.stButton > button[kind="primary"] {
background: linear-gradient(135deg, #2DD4BF, #14B8A6); color: #071019; border: none;
font-family: 'Space Grotesk', sans-serif; font-weight: 700; letter-spacing: 0.02em;
border-radius: 8px; padding: 0.65rem 1.5rem; box-shadow: 0 4px 20px rgba(45,212,191,0.25);
}
.stButton > button[kind="primary"]:hover { background: linear-gradient(135deg, #5EEAD4, #2DD4BF); }
/* Metric cards — glass */
[data-testid="stMetric"] {
background: rgba(20, 27, 45, 0.5); backdrop-filter: blur(16px) saturate(150%);
-webkit-backdrop-filter: blur(16px) saturate(150%); border: 1px solid rgba(255,255,255,0.08);
border-radius: 12px; padding: 1rem 1.2rem; box-shadow: 0 8px 24px rgba(0,0,0,0.22);
}
[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; color: #F1F5F9; }
[data-testid="stMetricLabel"] { color: #97A3B8; }
/* Dataframe — glass frame */
[data-testid="stDataFrame"] {
background: rgba(20, 27, 45, 0.35); backdrop-filter: blur(10px);
-webkit-backdrop-filter: blur(10px); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px;
}
/* Caption */
.stCaption, [data-testid="stCaptionContainer"] { color: #97A3B8 !important; }
/* ===================================================================
SIDEBAR NAVIGATION — professional banking dashboard nav
=================================================================== */
[data-testid="stSidebar"] {
background: linear-gradient(180deg, #0D1526 0%, #0B1120 100%);
border-right: 1px solid rgba(255,255,255,0.07);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0.5rem; }
.crs-brand {
display: flex; align-items: center; gap: 10px;
padding: 0.9rem 0.9rem 1.1rem 0.9rem;
border-bottom: 1px solid rgba(255,255,255,0.08);
margin-bottom: 0.75rem;
}
.crs-brand-icon {
width: 34px; height: 34px; min-width: 34px; border-radius: 9px;
background: linear-gradient(135deg, #2DD4BF, #14B8A6);
display: flex; align-items: center; justify-content: center;
color: #071019; font-size: 1rem; box-shadow: 0 4px 14px rgba(45,212,191,0.3);
}
.crs-brand-text { line-height: 1.15; overflow: hidden; white-space: nowrap; }
.crs-brand-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 0.95rem; color: #F1F5F9; }
.crs-brand-sub { font-family: 'JetBrains Mono', monospace; font-size: 0.62rem; letter-spacing: 0.08em; color: #2DD4BF; text-transform: uppercase; }
.crs-nav-section-label {
font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; letter-spacing: 0.12em;
color: #5A6785; text-transform: uppercase; padding: 0.4rem 0.9rem 0.35rem 0.9rem;
}
.crs-sidebar-nav { display: flex; flex-direction: column; gap: 3px; padding: 0 0.6rem; }
.crs-nav-item {
display: flex; align-items: center; gap: 13px;
padding: 0.62rem 0.75rem; border-radius: 9px;
color: #97A3B8; text-decoration: none !important;
font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 0.88rem;
border: 1px solid transparent;
transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease, transform 0.18s ease;
}
.crs-nav-item:hover {
background: rgba(45, 212, 191, 0.08); color: #E5E9F0;
border-color: rgba(45, 212, 191, 0.18); transform: translateX(2px);
}
.crs-nav-item.active {
background: linear-gradient(135deg, rgba(45,212,191,0.20), rgba(20,184,166,0.07));
color: #2DD4BF; border-color: rgba(45, 212, 191, 0.38);
box-shadow: 0 4px 16px rgba(45,212,191,0.14);
}
.crs-nav-item i { width: 17px; text-align: center; font-size: 0.92rem; flex-shrink: 0; }
.crs-nav-label { overflow: hidden; white-space: nowrap; }
.crs-sidebar-toggle-row { padding: 0 0.6rem 0.6rem 0.6rem; }
.crs-toggle-btn {
display: flex; align-items: center; justify-content: center; gap: 8px;
width: 100%; padding: 0.5rem; border-radius: 8px; text-decoration: none !important;
background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
color: #8895AB; font-size: 0.78rem; font-family: 'JetBrains Mono', monospace;
transition: all 0.18s ease;
}
.crs-toggle-btn:hover { background: rgba(45,212,191,0.1); color: #2DD4BF; border-color: rgba(45,212,191,0.25); }
.crs-sidebar-collapsed .crs-nav-label,
.crs-sidebar-collapsed .crs-brand-text,
.crs-sidebar-collapsed .crs-nav-section-label,
.crs-sidebar-collapsed .crs-toggle-label { display: none; }
.crs-sidebar-collapsed .crs-nav-item { justify-content: center; padding: 0.62rem 0.4rem; }
.crs-sidebar-collapsed .crs-brand { justify-content: center; padding: 0.9rem 0.4rem 1.1rem 0.4rem; }
.crs-sidebar-footer {
padding: 0.9rem; margin-top: 0.5rem; border-top: 1px solid rgba(255,255,255,0.07);
font-family: 'JetBrains Mono', monospace; font-size: 0.66rem; color: #5A6785;
}
/* Responsive: narrow viewports get an auto-collapsed feel from Streamlit's own
sidebar breakpoint; we just make sure content reflows cleanly. */
@media (max-width: 768px) {
.crs-title { font-size: 1.7rem !important; }
.crs-header-wrap { padding: 1.2rem 1.3rem; }
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Recommendation logic (Module 5)
# ---------------------------------------------------------------------
def get_recommendation(p):
    if p < 0.30:
        return "Approve Loan", "green"
    elif p < 0.60:
        return "Review Manually", "orange"
    else:
        return "Reject Application", "red"


def risk_category(p):
    if p < 0.30:
        return "Low Risk"
    elif p < 0.60:
        return "Medium Risk"
    else:
        return "High Risk"


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["features"], bundle["name"]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------------
# Prediction History helpers (new — does not touch scoring logic)
# ---------------------------------------------------------------------
def save_prediction_history(record: dict):
    """Append one scored applicant to the history CSV on disk."""
    file_exists = os.path.isfile(HISTORY_PATH)
    row_df = pd.DataFrame([record], columns=HISTORY_COLUMNS)
    row_df.to_csv(HISTORY_PATH, mode="a", header=not file_exists, index=False)


def load_prediction_history() -> pd.DataFrame:
    """Read the history CSV fresh (not cached, since it changes every prediction)."""
    if os.path.isfile(HISTORY_PATH):
        hist = pd.read_csv(HISTORY_PATH)
        if "Date Time" in hist.columns:
            hist["Date Time"] = pd.to_datetime(hist["Date Time"], errors="coerce")
        return hist
    return pd.DataFrame(columns=HISTORY_COLUMNS)


# ---------------------------------------------------------------------
# AUTHENTICATION GATE (module: extension only — independent of the ML
# code below. Nothing past this point runs until a user is logged in.)
# ---------------------------------------------------------------------
from authentication import auth as _auth
from authentication import login as _login
from authentication import utils as _auth_utils

_auth.init()

if not _auth.is_authenticated():
    _login.render()
    st.stop()

model, FEATURES, MODEL_NAME = load_model()
df = load_data()

# ---------------------------------------------------------------------
# SIDEBAR NAVIGATION (module: extension only — no ML/prediction logic
# lives here or is touched by it). Active page + collapsed state are
# kept in the URL query string so navigation survives Streamlit reruns.
# ---------------------------------------------------------------------
NAV_ITEMS = [
    ("dashboard", "Dashboard", "fa-solid fa-house"),
    ("score", "Score New Applicant", "fa-solid fa-user"),
    ("portfolio", "Portfolio Dashboard", "fa-solid fa-chart-pie"),
    ("batch", "Batch Scoring", "fa-solid fa-folder-open"),
    ("history", "Prediction History", "fa-solid fa-clock-rotate-left"),
    ("performance", "Model Performance", "fa-solid fa-chart-line"),
    ("settings", "Settings", "fa-solid fa-gear"),
]
VALID_PAGES = {key for key, _, _ in NAV_ITEMS}

# Role-based access: hide nav items the current user isn't allowed to
# see, and never let a page load via a hand-edited ?page= URL either.
_ALLOWED = _auth.allowed_pages()
NAV_ITEMS = [item for item in NAV_ITEMS if item[0] in _ALLOWED]

qp = st.query_params
page = qp.get("page", "dashboard")
if page not in VALID_PAGES or page not in _ALLOWED:
    page = "dashboard" if "dashboard" in _ALLOWED else (sorted(_ALLOWED)[0] if _ALLOWED else "dashboard")
collapsed = qp.get("collapsed", "0") == "1"

# Force the actual Streamlit sidebar width to shrink/expand with our
# collapsed state so icon-only mode is a real width change, not just CSS.
if collapsed:
    st.markdown("""
<style>
[data-testid="stSidebar"] { min-width: 84px !important; max-width: 84px !important; }
</style>
""", unsafe_allow_html=True)
else:
    st.markdown("""
<style>
[data-testid="stSidebar"] { min-width: 270px !important; max-width: 270px !important; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    sidebar_class = "crs-sidebar-collapsed" if collapsed else ""
    _auth_qp = _auth.token_query_param()  # "&auth=<token>" — keeps nav clicks logged in
    toggle_href = f"?page={page}&collapsed={'0' if collapsed else '1'}{_auth_qp}"
    toggle_icon = "fa-angles-right" if collapsed else "fa-angles-left"

    nav_html = f'<div class="{sidebar_class}">'
    nav_html += (
        '<div class="crs-brand">'
        '<div class="crs-brand-icon"><i class="fa-solid fa-shield-halved"></i></div>'
        '<div class="crs-brand-text">'
        '<div class="crs-brand-title">Credit Risk</div>'
        '<div class="crs-brand-sub">Banking Suite</div>'
        '</div>'
        '</div>'
    )
    nav_html += (
        '<div class="crs-sidebar-toggle-row">'
        f'<a class="crs-toggle-btn" href="{toggle_href}" target="_self">'
        f'<i class="fa-solid {toggle_icon}"></i>'
        '<span class="crs-toggle-label">Collapse</span>'
        '</a>'
        '</div>'
    )
    nav_html += '<div class="crs-nav-section-label">Navigation</div>'
    nav_html += '<div class="crs-sidebar-nav">'
    for key, label, icon in NAV_ITEMS:
        active_cls = "active" if page == key else ""
        href = f"?page={key}&collapsed={'1' if collapsed else '0'}{_auth_qp}"
        nav_html += (
            f'<a class="crs-nav-item {active_cls}" href="{href}" target="_self">'
            f'<i class="{icon}"></i><span class="crs-nav-label">{label}</span>'
            '</a>'
        )
    nav_html += "</div>"
    nav_html += (
        '<div class="crs-sidebar-footer crs-brand-text">'
        f'Model: {MODEL_NAME}<br>Records: {len(df):,}'
        '</div>'
    )
    nav_html += "</div>"
    st.markdown(nav_html, unsafe_allow_html=True)

    if not collapsed:
        _auth_utils.render_profile_card()

PAGE_TITLES = {
    "dashboard": ("OVERVIEW", "Dashboard", f"A snapshot of your credit risk portfolio across {len(df):,} customer records"),
    "score": ("RISK ENGINE — RANDOM FOREST", "Score New Applicant", "Enter applicant details to get an instant default-risk prediction"),
    "portfolio": ("PORTFOLIO ANALYTICS", "Portfolio Dashboard", f"Exploring trends across {len(df):,} customer records"),
    "batch": ("BULK SCORING", "Batch Scoring", "Upload a CSV of applicants to score in bulk"),
    "history": ("AUDIT LOG", "Prediction History", "Every applicant scored is automatically logged here"),
    "performance": ("MODEL DIAGNOSTICS", "Model Performance", "How the deployed model performs and what drives its decisions"),
    "settings": ("CONFIGURATION", "Settings", "System information and current scoring configuration"),
}
_eyebrow, _title, _subtitle = PAGE_TITLES[page]
st.markdown(f"""
<div class="crs-header-wrap">
<div class="crs-eyebrow">{_eyebrow}</div>
<h1 class="crs-title">{_title}</h1>
<div class="crs-subtitle">{_subtitle}</div>
</div>
""", unsafe_allow_html=True)

# =======================================================================
# TAB 1: Single applicant scoring form
# =======================================================================
if page == "dashboard":
    st.markdown("### Portfolio at a Glance")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", len(df))
    k2.metric("Default Rate", f"{df['Default'].mean()*100:.1f}%")
    k3.metric("Avg Loan Amount", f"{df['LoanAmount'].mean():.0f}K")
    k4.metric("Avg Credit Score", f"{df['Credit_Score'].mean():.0f}")

    st.markdown("<br>", unsafe_allow_html=True)
    hist_df = load_prediction_history()
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("#### Recent Activity")
        if hist_df.empty:
            st.info("No predictions scored yet. Use **Score New Applicant** to get started.")
        else:
            recent = hist_df.sort_values("Date Time", ascending=False).head(5)
            for _, r in recent.iterrows():
                badge_hex = {"Low Risk": "#34D399", "Medium Risk": "#F5A623", "High Risk": "#EF4444"}
                color = badge_hex.get(r["Risk Category"], "#97A3B8")
                date_str = r["Date Time"].strftime("%Y-%m-%d %H:%M") if pd.notna(r["Date Time"]) else "—"
                st.markdown(f"""
<div style="display:flex; justify-content:space-between; align-items:center;
background:rgba(20,27,45,0.5); border:1px solid rgba(255,255,255,0.08);
border-radius:10px; padding:0.7rem 1rem; margin-bottom:0.5rem;">
<div>
<div style="font-family:'Space Grotesk',sans-serif; font-weight:600; color:#E5E9F0;">{r['Customer Name']}</div>
<div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#8895AB;">{date_str}</div>
</div>
<span style="background:{color}22; color:{color}; border:1px solid {color};
padding:3px 10px; border-radius:999px; font-family:'JetBrains Mono',monospace;
font-size:0.72rem; font-weight:600;">{r['Risk Category']}</span>
</div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown("#### Overall Risk Split")
        fig, ax = plt.subplots(figsize=(5, 3.6))
        df["Default"].value_counts().rename({0: "Low Risk", 1: "High Risk"}).plot(
            kind="pie", autopct="%1.1f%%", colors=["#34D399", "#EF4444"], ylabel="", ax=ax
        )
        st.pyplot(fig)

    st.caption("Use the sidebar to score applicants, explore the portfolio, run batch scoring, "
               "review history, or check model performance.")

if page == "score":
    st.markdown("### Enter Applicant Details")

    applicant_name = st.text_input("Applicant Name", placeholder="e.g. Ramesh Kumar")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 18, 100, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.number_input("Dependents", min_value=0, max_value=20, value=0, step=1)

    with col2:
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["Yes", "No"])
        applicant_income = st.number_input(
            "Applicant Monthly Income", min_value=0, value=50000, step=1000
        )
        coapplicant_income = st.number_input(
            "Coapplicant Monthly Income", min_value=0, value=0, step=1000
        )

    with col3:
        loan_amount_actual = st.number_input(
            "Loan Amount", min_value=1000, value=1500000, step=10000,
            help="Enter the full loan amount requested (e.g. 1500000 for 15 lakh)."
        )
        loan_amount = loan_amount_actual / 1000  # model was trained on amounts in thousands
        loan_term = st.number_input(
            "Loan Term (months)", min_value=6, max_value=480, value=360, step=6
        )
        credit_history = st.selectbox("Credit History", ["Good (1)", "Bad (0)"])
        credit_score = st.slider("Credit Score", 300, 900, 650)

    col4, col5 = st.columns(2)
    with col4:
        existing_loans = st.slider("Existing Loans", 0, 10, 0)
    with col5:
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    if st.button("Predict Risk", type="primary"):
        enc_map = {
            "Gender": {"Female": 0, "Male": 1},
            "Married": {"No": 0, "Yes": 1},
            "Education": {"Graduate": 0, "Not Graduate": 1},
            "Self_Employed": {"No": 0, "Yes": 1},
            "Property_Area": {"Rural": 0, "Semiurban": 1, "Urban": 2},
        }
        credit_hist_val = 1 if "Good" in credit_history else 0
        total_income = applicant_income + coapplicant_income
        loan_to_income = (loan_amount * 1000) / (total_income + 1)
        emi_approx = (loan_amount * 1000) / loan_term

        row = pd.DataFrame([{
            "Age": age,
            "Gender_enc": enc_map["Gender"][gender],
            "Married_enc": enc_map["Married"][married],
            "Dependents": dependents,
            "Education_enc": enc_map["Education"][education],
            "Self_Employed_enc": enc_map["Self_Employed"][self_employed],
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_hist_val,
            "Credit_Score": credit_score,
            "Existing_Loans": existing_loans,
            "Property_Area_enc": enc_map["Property_Area"][property_area],
            "TotalIncome": total_income,
            "LoanToIncomeRatio": loan_to_income,
            "EMI_Approx": emi_approx,
        }])[FEATURES]

        prob_default = model.predict_proba(row)[0][1]
        rec_text, rec_color = get_recommendation(prob_default)
        category = risk_category(prob_default)

        # --- Save to Prediction History (extension only, scoring above is untouched) ---
        save_prediction_history({
            "Customer Name": applicant_name.strip() if applicant_name.strip() else "Unnamed Applicant",
            "Age": age,
            "Credit Score": credit_score,
            "Loan Amount": loan_amount_actual,
            "Default Probability": round(prob_default, 4),
            "Risk Category": category,
            "Recommendation": rec_text,
            "Date Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

        tier_hex = {"green": "#34D399", "orange": "#F5A623", "red": "#EF4444"}[rec_color]
        pct = prob_default * 100
        display_name = applicant_name.strip() if applicant_name.strip() else "This Applicant"

        st.markdown(f"""
<div style="font-family:'Space Grotesk',sans-serif; font-size:1.1rem; color:#97A3B8; margin-top:1.5rem;">
Risk Profile — <span style="color:#F1F5F9; font-weight:700;">{display_name}</span>
</div>
""", unsafe_allow_html=True)

        st.markdown(f"""
<div style="background:rgba(20,27,45,0.5); backdrop-filter:blur(18px) saturate(150%); -webkit-backdrop-filter:blur(18px) saturate(150%);
border:1px solid rgba(255,255,255,0.08); border-left:4px solid {tier_hex};
border-radius:14px; padding:1.6rem 1.8rem; margin-top:0.6rem; box-shadow:0 10px 34px rgba(0,0,0,0.3);">
<div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:1.5rem;">
<div>
<div style="font-family:'JetBrains Mono',monospace; font-size:0.75rem; letter-spacing:0.1em; color:#8895AB; text-transform:uppercase;">Default Probability</div>
<div style="font-family:'JetBrains Mono',monospace; font-size:2.8rem; font-weight:700; color:#F1F5F9; line-height:1.1;">{pct:.1f}%</div>
</div>
<div>
<div style="font-family:'JetBrains Mono',monospace; font-size:0.75rem; letter-spacing:0.1em; color:#8895AB; text-transform:uppercase;">Risk Category</div>
<div style="font-family:'Space Grotesk',sans-serif; font-size:1.4rem; font-weight:700; color:{tier_hex}; margin-top:0.3rem;">{category}</div>
</div>
<div>
<div style="font-family:'JetBrains Mono',monospace; font-size:0.75rem; letter-spacing:0.1em; color:#8895AB; text-transform:uppercase;">Recommendation</div>
<div style="font-family:'Space Grotesk',sans-serif; font-size:1.4rem; font-weight:700; color:{tier_hex}; margin-top:0.3rem;">{rec_text}</div>
</div>
</div>
<div style="margin-top:1.5rem;">
<div style="position:relative; height:10px; border-radius:5px;
background:linear-gradient(90deg, #34D399 0%, #34D399 30%, #F5A623 30%, #F5A623 60%, #EF4444 60%, #EF4444 100%);">
<div style="position:absolute; left:{pct}%; top:-6px; transform:translateX(-50%);
width:3px; height:22px; background:#F1F5F9; border-radius:2px;
box-shadow:0 0 6px rgba(241,245,249,0.8);"></div>
</div>
<div style="display:flex; justify-content:space-between; font-family:'JetBrains Mono',monospace;
font-size:0.7rem; color:#8895AB; margin-top:0.4rem;">
<span>0% — LOW</span><span>30%</span><span>60%</span><span>100% — HIGH</span>
</div>
</div>
</div>
""", unsafe_allow_html=True)

# =======================================================================
# TAB 2: Portfolio-level dashboard
# =======================================================================
if page == "portfolio":
    st.markdown("### Portfolio Overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", len(df))
    k2.metric("Default Rate", f"{df['Default'].mean()*100:.1f}%")
    k3.metric("Avg Loan Amount", f"{df['LoanAmount'].mean():.0f}K")
    k4.metric("Avg Credit Score", f"{df['Credit_Score'].mean():.0f}")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.histplot(df["TotalIncome"], bins=30, kde=True, ax=ax, color="#2DD4BF")
        ax.set_title("Total Income Distribution")
        st.pyplot(fig)

    with c2:
        fig, ax = plt.subplots(figsize=(5, 4))
        area_default = df.groupby("Property_Area")["Default"].mean().reset_index()
        sns.barplot(data=area_default, x="Property_Area", y="Default", hue="Property_Area",
                    legend=False, ax=ax, palette=["#2DD4BF", "#0EA5A0", "#0F766E"])
        ax.set_title("Default Rate by Property Area")
        st.pyplot(fig)

    c3, c4 = st.columns(2)
    with c3:
        fig, ax = plt.subplots(figsize=(5, 4))
        credit_default = df.groupby("Credit_History")["Default"].mean().reset_index()
        sns.barplot(data=credit_default, x="Credit_History", y="Default", hue="Credit_History",
                    legend=False, ax=ax, palette=["#EF4444", "#34D399"])
        ax.set_title("Default Rate by Credit History")
        st.pyplot(fig)

    with c4:
        fig, ax = plt.subplots(figsize=(5, 4))
        df["Default"].value_counts().rename({0: "Low Risk", 1: "High Risk"}).plot(
            kind="pie", autopct="%1.1f%%", colors=["#34D399", "#EF4444"], ylabel="", ax=ax
        )
        ax.set_title("Overall Risk Split")
        st.pyplot(fig)

    st.markdown("### Raw Customer Data")
    st.dataframe(df.head(100), use_container_width=True)

# =======================================================================
# TAB 3: Batch scoring
# =======================================================================
if page == "batch":
    st.markdown("### Upload a CSV of applicants to score in bulk")
    st.caption("CSV must contain the same raw columns as the training data "
               "(Age, Gender, Married, Dependents, Education, Self_Employed, "
               "ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, "
               "Credit_History, Credit_Score, Existing_Loans, Property_Area).")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        new_df = pd.read_csv(uploaded)
        enc_map = {
            "Gender": {"Female": 0, "Male": 1},
            "Married": {"No": 0, "Yes": 1},
            "Education": {"Graduate": 0, "Not Graduate": 1},
            "Self_Employed": {"No": 0, "Yes": 1},
            "Property_Area": {"Rural": 0, "Semiurban": 1, "Urban": 2},
        }
        for col, mapping in enc_map.items():
            new_df[col + "_enc"] = new_df[col].map(mapping)

        new_df["TotalIncome"] = new_df["ApplicantIncome"] + new_df["CoapplicantIncome"]
        new_df["LoanToIncomeRatio"] = new_df["LoanAmount"] * 1000 / (new_df["TotalIncome"] + 1)
        new_df["EMI_Approx"] = (new_df["LoanAmount"] * 1000) / new_df["Loan_Amount_Term"]

        probs = model.predict_proba(new_df[FEATURES])[:, 1]
        new_df["Default_Probability"] = probs
        new_df["Risk_Category"] = [risk_category(p) for p in probs]
        new_df["Recommendation"] = [get_recommendation(p)[0] for p in probs]

        st.success(f"Scored {len(new_df)} applicants")
        st.dataframe(new_df, use_container_width=True)

        csv = new_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Scored Results", csv, "scored_applicants.csv", "text/csv")

# =======================================================================
# TAB 4: Prediction History
# =======================================================================
if page == "history":
    st.markdown("### Prediction History")
    st.caption("Every applicant scored in the 'Score New Applicant' tab is automatically logged here.")

    history_df = load_prediction_history()

    if history_df.empty:
        st.info("No predictions have been made yet. Score an applicant in the first tab to see it appear here.")
    else:
        # ---- Controls: search, filter, sort ----
        f1, f2, f3, f4 = st.columns([2, 1.3, 1.3, 1])
        with f1:
            search_name = st.text_input("Search by Customer Name", placeholder="e.g. Ramesh")
        with f2:
            risk_filter = st.selectbox(
                "Filter by Risk Category", ["All", "Low Risk", "Medium Risk", "High Risk"]
            )
        with f3:
            sort_order = st.selectbox("Sort by Date", ["Newest First", "Oldest First"])
        with f4:
            rows_per_page = st.selectbox("Rows / page", [10, 25, 50], index=0)

        filtered = history_df.copy()

        if search_name.strip():
            filtered = filtered[
                filtered["Customer Name"].str.contains(search_name.strip(), case=False, na=False)
            ]

        if risk_filter != "All":
            filtered = filtered[filtered["Risk Category"] == risk_filter]

        filtered = filtered.sort_values(
            "Date Time", ascending=(sort_order == "Oldest First")
        ).reset_index(drop=True)

        st.markdown(f"**{len(filtered)}** record(s) found")

        # ---- Download (full filtered set, not just current page) ----
        dl_csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", dl_csv, "prediction_history.csv", "text/csv")

        # ---- Pagination ----
        total_rows = len(filtered)
        total_pages = max(1, math.ceil(total_rows / rows_per_page))
        hist_page = st.number_input(
            "Page", min_value=1, max_value=total_pages, value=1, step=1, key="history_page"
        )
        start = (hist_page - 1) * rows_per_page
        end = start + rows_per_page
        page_df = filtered.iloc[start:end]

        # ---- Professional table with colored risk badges ----
        badge_hex = {"Low Risk": "#34D399", "Medium Risk": "#F5A623", "High Risk": "#EF4444"}

        rows_html = ""
        for _, r in page_df.iterrows():
            color = badge_hex.get(r["Risk Category"], "#97A3B8")
            date_str = (
                r["Date Time"].strftime("%Y-%m-%d %H:%M")
                if pd.notna(r["Date Time"]) else "—"
            )
            rows_html += f"""
            <tr>
                <td>{r['Customer Name']}</td>
                <td>{int(r['Age'])}</td>
                <td>{int(r['Credit Score'])}</td>
                <td>{r['Loan Amount']:,.0f}</td>
                <td>{r['Default Probability']*100:.1f}%</td>
                <td><span style="background:{color}22; color:{color}; border:1px solid {color};
                     padding:3px 10px; border-radius:999px; font-family:'JetBrains Mono',monospace;
                     font-size:0.72rem; font-weight:600;">{r['Risk Category']}</span></td>
                <td>{r['Recommendation']}</td>
                <td style="font-family:'JetBrains Mono',monospace; color:#8895AB; font-size:0.8rem;">{date_str}</td>
            </tr>
            """

        table_html = f"""
        <div style="background:rgba(20,27,45,0.5); backdrop-filter:blur(16px) saturate(150%);
                    -webkit-backdrop-filter:blur(16px) saturate(150%); border:1px solid rgba(255,255,255,0.08);
                    border-radius:12px; padding:0.5rem 1rem 1rem 1rem; overflow-x:auto; margin-top:0.5rem;">
        <table style="width:100%; border-collapse:collapse; font-family:'Inter',sans-serif; color:#E5E9F0;">
            <thead>
                <tr style="border-bottom:1px solid rgba(255,255,255,0.12); text-align:left;">
                    <th style="padding:10px 8px; color:#97A3B8; font-family:'Space Grotesk',sans-serif; font-size:0.8rem;">Customer Name</th>
                    <th style="padding:10px 8px; color:#97A3B8; font-family:'Space Grotesk',sans-serif; font-size:0.8rem;">Age</th>
                    <th style="padding:10px 8px; color:#97A3B8; font-family:'Space Grotesk',sans-serif; font-size:0.8rem;">Credit Score</th>
                    <th style="padding:10px 8px; color:#97A3B8; font-family:'Space Grotesk',sans-serif; font-size:0.8rem;">Loan Amount</th>
                    <th style="padding:10px 8px; color:#97A3B8; font-family:'Space Grotesk',sans-serif; font-size:0.8rem;">Default Prob.</th>
                    <th style="padding:10px 8px; color:#97A3B8; font-family:'Space Grotesk',sans-serif; font-size:0.8rem;">Risk Category</th>
                    <th style="padding:10px 8px; color:#97A3B8; font-family:'Space Grotesk',sans-serif; font-size:0.8rem;">Recommendation</th>
                    <th style="padding:10px 8px; color:#97A3B8; font-family:'Space Grotesk',sans-serif; font-size:0.8rem;">Date & Time</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
        </div>
        """
        # NOTE: table_html is built from nested/indented triple-quoted f-strings,
        # so every line carries leading whitespace from the Python source
        # indentation. Streamlit's markdown renderer treats 4+ leading spaces
        # as an "indented code block" and prints the raw HTML as text instead
        # of rendering it. Stripping each line's leading/trailing whitespace
        # fixes that without changing the HTML itself.
        table_html = "\n".join(line.strip() for line in table_html.strip().splitlines())
        st.markdown(table_html, unsafe_allow_html=True)

        st.caption(f"Showing {start+1}-{min(end, total_rows)} of {total_rows} • Page {hist_page} of {total_pages}")

# =======================================================================
# PAGE: Model Performance (new — reads existing reports, no retraining
# and no change to the deployed model/prediction logic)
# =======================================================================
if page == "performance":
    comparison_path = os.path.join(BASE, "reports", "model_comparison.csv")
    importance_path = os.path.join(BASE, "reports", "feature_importance.csv")

    st.markdown(f"### Deployed Model: `{MODEL_NAME}`")

    if os.path.isfile(comparison_path):
        comp_df = pd.read_csv(comparison_path)
        deployed_row = comp_df[comp_df["Model"] == MODEL_NAME]
        if not deployed_row.empty:
            r = deployed_row.iloc[0]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"{r['Accuracy']*100:.1f}%")
            m2.metric("Precision", f"{r['Precision']*100:.1f}%")
            m3.metric("Recall", f"{r['Recall']*100:.1f}%")
            m4.metric("F1 Score", f"{r['F1']*100:.1f}%")
            m5.metric("ROC AUC", f"{r['ROC_AUC']*100:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Model Comparison")
            metrics_long = comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig, ax = plt.subplots(figsize=(6, 4.2))
            sns.barplot(data=metrics_long, x="Metric", y="Score", hue="Model", ax=ax,
                        palette=["#2DD4BF", "#F5A623", "#8895AB"])
            ax.set_ylim(0, 1)
            ax.legend(fontsize=8)
            ax.set_title("Accuracy / Precision / Recall / F1 / ROC AUC")
            st.pyplot(fig)
        with c2:
            st.markdown("#### Leaderboard")
            st.dataframe(
                comp_df.sort_values("ROC_AUC", ascending=False).reset_index(drop=True),
                use_container_width=True,
            )
    else:
        st.info("Model comparison report not found in `reports/model_comparison.csv`.")

    st.markdown("<br>", unsafe_allow_html=True)

    if os.path.isfile(importance_path):
        imp_df = pd.read_csv(importance_path)
        # The CSV's first column is often saved without a proper header
        # (shows up as "" or "Unnamed: 0" depending on pandas version), so
        # normalize to the two columns this page actually needs.
        if list(imp_df.columns[:2]) != ["Feature", "Importance"]:
            imp_df = imp_df.iloc[:, :2]
            imp_df.columns = ["Feature", "Importance"]
        imp_df = imp_df.sort_values("Importance", ascending=False)

        st.markdown("#### Feature Importance")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=imp_df, x="Importance", y="Feature", ax=ax, color="#2DD4BF")
        ax.set_title(f"What drives {MODEL_NAME}'s predictions")
        st.pyplot(fig)

        with st.expander("View raw feature importance table"):
            st.dataframe(imp_df.reset_index(drop=True), use_container_width=True)
    else:
        st.info("Feature importance report not found in `reports/feature_importance.csv`.")

# =======================================================================
# PAGE: Settings (new — read-only system/configuration info;
# does not modify prediction logic or thresholds used by the model)
# =======================================================================
if page == "settings":
    st.markdown("### System Information")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(f"""
<div style="background:rgba(20,27,45,0.5); border:1px solid rgba(255,255,255,0.08);
border-radius:12px; padding:1.3rem 1.5rem;">
<div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#8895AB;
text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.6rem;">Model</div>
<div style="font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.1rem; color:#F1F5F9;">{MODEL_NAME}</div>
<div style="font-family:'JetBrains Mono',monospace; font-size:0.8rem; color:#97A3B8; margin-top:0.3rem;">{len(FEATURES)} input features</div>
</div>
""", unsafe_allow_html=True)
    with s2:
        st.markdown(f"""
<div style="background:rgba(20,27,45,0.5); border:1px solid rgba(255,255,255,0.08);
border-radius:12px; padding:1.3rem 1.5rem;">
<div style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#8895AB;
text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.6rem;">Dataset</div>
<div style="font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.1rem; color:#F1F5F9;">{len(df):,} records</div>
<div style="font-family:'JetBrains Mono',monospace; font-size:0.8rem; color:#97A3B8; margin-top:0.3rem;">clean_loan_data.csv</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Risk Classification Thresholds")
    st.caption("These are the thresholds currently used by the recommendation engine (read-only).")
    t1, t2, t3 = st.columns(3)
    t1.markdown("""
<div style="border-left:4px solid #34D399; background:rgba(52,211,153,0.08); border-radius:8px; padding:0.9rem 1.1rem;">
<div style="font-family:'Space Grotesk',sans-serif; font-weight:700; color:#34D399;">Low Risk</div>
<div style="font-family:'JetBrains Mono',monospace; color:#97A3B8; font-size:0.85rem;">Default Probability &lt; 30%</div>
<div style="font-family:'JetBrains Mono',monospace; color:#8895AB; font-size:0.8rem;">→ Approve Loan</div>
</div>
""", unsafe_allow_html=True)
    t2.markdown("""
<div style="border-left:4px solid #F5A623; background:rgba(245,166,35,0.08); border-radius:8px; padding:0.9rem 1.1rem;">
<div style="font-family:'Space Grotesk',sans-serif; font-weight:700; color:#F5A623;">Medium Risk</div>
<div style="font-family:'JetBrains Mono',monospace; color:#97A3B8; font-size:0.85rem;">30% – 60%</div>
<div style="font-family:'JetBrains Mono',monospace; color:#8895AB; font-size:0.8rem;">→ Review Manually</div>
</div>
""", unsafe_allow_html=True)
    t3.markdown("""
<div style="border-left:4px solid #EF4444; background:rgba(239,68,68,0.08); border-radius:8px; padding:0.9rem 1.1rem;">
<div style="font-family:'Space Grotesk',sans-serif; font-weight:700; color:#EF4444;">High Risk</div>
<div style="font-family:'JetBrains Mono',monospace; color:#97A3B8; font-size:0.85rem;">Default Probability &ge; 60%</div>
<div style="font-family:'JetBrains Mono',monospace; color:#8895AB; font-size:0.8rem;">→ Reject Application</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Data & Storage Paths")
    _path_rows = [
        ("Model file", MODEL_PATH),
        ("Dataset file", DATA_PATH),
        ("Prediction history", HISTORY_PATH),
    ]
    _label_w = max(len(label) for label, _ in _path_rows)
    _rows_html = "".join(
        f'<div style="display:flex; gap:0.6rem; padding:0.15rem 0;">'
        f'<span style="flex:0 0 auto; min-width:{_label_w + 2}ch; color:#8895AB;">{label}:</span>'
        f'<span style="color:#E5E9F0; word-break:break-all; white-space:pre-wrap;">{path}</span>'
        f'</div>'
        for label, path in _path_rows
    )
    st.markdown(f"""
<div style="background:rgba(20,27,45,0.5); border:1px solid rgba(255,255,255,0.08);
border-radius:12px; padding:1.1rem 1.3rem; font-family:'JetBrains Mono',monospace;
font-size:0.85rem; line-height:1.6; overflow-wrap:anywhere;">
{_rows_html}
</div>
""", unsafe_allow_html=True)
    st.caption("Thresholds and file paths are fixed by the scoring engine in this build and are shown here for transparency only.")
