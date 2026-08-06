"""
02_eda.py  -->  MODULE 2: Exploratory Data Analysis
------------------------------------------------------
Generates charts that explore:
  - Customer income patterns
  - Loan amounts
  - Credit history
  - Default trends
  - Risk distribution
All charts are saved as PNG files in reports/ so you can drop them
straight into your project report / PPT.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "clean_loan_data.csv"))
OUT = os.path.join(PROJECT_ROOT, "reports") + os.sep

# 1. Income distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["TotalIncome"], bins=40, kde=True, color="#4C72B0")
plt.title("Customer Total Income Distribution")
plt.xlabel("Total Income")
plt.tight_layout()
plt.savefig(OUT + "income_distribution.png", dpi=150)
plt.close()

# 2. Loan amount distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["LoanAmount"], bins=40, kde=True, color="#DD8452")
plt.title("Loan Amount Distribution (in thousands)")
plt.xlabel("Loan Amount")
plt.tight_layout()
plt.savefig(OUT + "loan_amount_distribution.png", dpi=150)
plt.close()

# 3. Credit history vs default rate
credit_default = df.groupby("Credit_History")["Default"].mean().reset_index()
plt.figure(figsize=(6, 5))
sns.barplot(data=credit_default, x="Credit_History", y="Default", palette=["#C44E52", "#55A868"])
plt.title("Default Rate by Credit History (0=Bad, 1=Good)")
plt.ylabel("Default Rate")
plt.tight_layout()
plt.savefig(OUT + "default_by_credit_history.png", dpi=150)
plt.close()

# 4. Default trend by property area
area_default = df.groupby("Property_Area")["Default"].mean().reset_index()
plt.figure(figsize=(6, 5))
sns.barplot(data=area_default, x="Property_Area", y="Default", palette="Blues_d")
plt.title("Default Rate by Property Area")
plt.ylabel("Default Rate")
plt.tight_layout()
plt.savefig(OUT + "default_by_area.png", dpi=150)
plt.close()

# 5. Overall risk distribution (target balance)
plt.figure(figsize=(6, 5))
df["Default"].value_counts().rename({0: "Low Risk (Repaid)", 1: "High Risk (Default)"}).plot(
    kind="pie", autopct="%1.1f%%", colors=["#55A868", "#C44E52"], ylabel=""
)
plt.title("Overall Risk Distribution")
plt.tight_layout()
plt.savefig(OUT + "risk_distribution_pie.png", dpi=150)
plt.close()

# 6. Correlation heatmap of key numeric features
key_cols = ["Age", "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Credit_History", "Credit_Score", "TotalIncome",
            "LoanToIncomeRatio", "Existing_Loans", "Default"]
plt.figure(figsize=(9, 7))
sns.heatmap(df[key_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap - Key Risk Factors")
plt.tight_layout()
plt.savefig(OUT + "correlation_heatmap.png", dpi=150)
plt.close()

# 7. Loan amount vs income, colored by default
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df.sample(min(800, len(df))), x="TotalIncome", y="LoanAmount",
                 hue="Default", palette=["#55A868", "#C44E52"], alpha=0.6)
plt.title("Loan Amount vs Total Income (colored by Default)")
plt.tight_layout()
plt.savefig(OUT + "loan_vs_income_scatter.png", dpi=150)
plt.close()

print("EDA complete. 7 charts saved to reports/ folder:")
for f in sorted(os.listdir(OUT)):
    if f.endswith(".png"):
        print(" -", f)
