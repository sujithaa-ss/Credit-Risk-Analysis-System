"""
04_recommendation.py  -->  MODULE 5: Final Recommendation System
---------------------------------------------------------------------
Turns a model's risk probability into a business decision:
  - Approve Loan       : low risk (default probability < 30%)
  - Review Manually    : borderline (30% - 60%)
  - Reject Application : high risk (> 60%)

This same function is reused by the Streamlit dashboard.
"""

def get_recommendation(default_probability: float) -> str:
    """
    default_probability: model's predicted probability (0-1) that the
    applicant will default on the loan.
    """
    if default_probability < 0.30:
        return "Approve Loan"
    elif default_probability < 0.60:
        return "Review Manually"
    else:
        return "Reject Application"


def risk_category(default_probability: float) -> str:
    if default_probability < 0.30:
        return "Low Risk"
    elif default_probability < 0.60:
        return "Medium Risk"
    else:
        return "High Risk"


if __name__ == "__main__":
    # quick manual test
    for p in [0.05, 0.25, 0.45, 0.7, 0.9]:
        print(f"Default prob {p:.2f} -> {risk_category(p)} -> {get_recommendation(p)}")
