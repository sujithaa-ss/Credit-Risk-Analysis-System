"""
generate_dataset.py
--------------------
Creates a realistic synthetic Credit Risk dataset that mimics the structure
of the Kaggle "Loan Prediction" / "Credit Risk" datasets mentioned in the
project brief.

Columns match what a real loan-approval dataset looks like:
customer demographics, income, loan details, credit history, and the
target label (Default: 1 = defaulted/high risk, 0 = repaid/low risk).

If you get the real Kaggle dataset later, just replace the CSV at
data/raw_loan_data.csv with the same column names and every other
script will keep working without changes.
"""

import os
import numpy as np
import pandas as pd

# Folder this script lives in (works on any machine, any OS)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

np.random.seed(42)
N = 3000  # number of customers

# ---- Core applicant attributes ----
age = np.random.randint(21, 65, N)
gender = np.random.choice(["Male", "Female"], N, p=[0.6, 0.4])
married = np.random.choice(["Yes", "No"], N, p=[0.65, 0.35])
dependents = np.random.choice([0, 1, 2, 3], N, p=[0.5, 0.2, 0.2, 0.1])
education = np.random.choice(["Graduate", "Not Graduate"], N, p=[0.7, 0.3])
self_employed = np.random.choice(["Yes", "No"], N, p=[0.15, 0.85])

# ---- Financial attributes ----
applicant_income = np.random.gamma(shape=5, scale=1200, size=N).round(0)
coapplicant_income = np.random.gamma(shape=2, scale=800, size=N).round(0)
coapplicant_income = np.where(married == "No", 0, coapplicant_income)

loan_amount = (np.random.gamma(shape=4, scale=35, size=N)).round(0)  # in thousands
loan_term = np.random.choice([120, 180, 240, 300, 360], N, p=[0.1, 0.15, 0.15, 0.2, 0.4])

credit_history = np.random.choice([1, 0], N, p=[0.78, 0.22])  # 1 = good history
property_area = np.random.choice(["Urban", "Semiurban", "Rural"], N, p=[0.4, 0.35, 0.25])

existing_loans = np.random.poisson(0.6, N)
credit_score = np.clip(np.random.normal(650, 90, N), 300, 900).round(0)

# ---- Build a realistic default probability (hidden "ground truth" logic) ----
risk_score = (
    -0.004 * (credit_score - 650)
    - 0.6 * credit_history
    + 0.15 * existing_loans
    + 0.02 * (loan_amount / (applicant_income / 1000 + 1))
    - 0.15 * (education == "Graduate").astype(int)
    + 0.1 * (self_employed == "Yes").astype(int)
    + np.random.normal(0, 0.6, N)  # noise
)

default_prob = 1 / (1 + np.exp(-risk_score))
default = (default_prob > 0.5).astype(int)

df = pd.DataFrame({
    "CustomerID": [f"CUST{1000+i}" for i in range(N)],
    "Age": age,
    "Gender": gender,
    "Married": married,
    "Dependents": dependents,
    "Education": education,
    "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income,
    "CoapplicantIncome": coapplicant_income,
    "LoanAmount": loan_amount,
    "Loan_Amount_Term": loan_term,
    "Credit_History": credit_history,
    "Credit_Score": credit_score,
    "Existing_Loans": existing_loans,
    "Property_Area": property_area,
    "Default": default,
})

# ---- Inject real-world messiness (so Module 1 has real work to do) ----
# 1. Missing values
for col, frac in [("LoanAmount", 0.04), ("Credit_History", 0.03),
                   ("Self_Employed", 0.05), ("Dependents", 0.02),
                   ("Gender", 0.01)]:
    idx = df.sample(frac=frac, random_state=1).index
    df.loc[idx, col] = np.nan

# 2. Duplicate rows
dupes = df.sample(n=40, random_state=2)
df = pd.concat([df, dupes], ignore_index=True)

# 3. Shuffle
df = df.sample(frac=1, random_state=3).reset_index(drop=True)

df.to_csv(os.path.join(SCRIPT_DIR, "raw_loan_data.csv"), index=False)
print(f"Dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())
