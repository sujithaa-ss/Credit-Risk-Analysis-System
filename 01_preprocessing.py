"""
01_preprocessing.py  -->  MODULE 1: Data Collection & Preprocessing
--------------------------------------------------------------------
What this does (in plain English):
1. Loads the raw customer loan dataset
2. Removes duplicate rows
3. Fills in missing values sensibly (median for numbers, mode for categories)
4. Encodes text categories (like "Yes"/"No") into numbers the ML model can use
5. Normalizes (scales) the important numeric columns
6. Saves a clean file ready for analysis and modeling
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# notebooks/ is one level below the project root, data/ is a sibling folder
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(PROJECT_ROOT, "data", "raw_loan_data.csv")
CLEAN_PATH = os.path.join(PROJECT_ROOT, "data", "clean_loan_data.csv")

# ---- 1. Load data ----
df = pd.read_csv(RAW_PATH)
print("Raw shape:", df.shape)
print("\nMissing values per column:\n", df.isnull().sum()[df.isnull().sum() > 0])

# ---- 2. Remove duplicates ----
before = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c != "CustomerID"])
print(f"\nRemoved {before - len(df)} duplicate rows")

# ---- 3. Handle missing values ----
# Numeric columns -> fill with median (robust to outliers)
num_cols = ["LoanAmount", "Credit_History"]
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Categorical columns -> fill with mode (most frequent value)
cat_cols_missing = ["Self_Employed", "Gender"]
for col in cat_cols_missing:
    df[col] = df[col].fillna(df[col].mode()[0])

# Dependents: fill missing with 0 (most common household size)
df["Dependents"] = df["Dependents"].fillna(0)

print("\nMissing values after cleaning:", df.isnull().sum().sum())

# ---- 4. Encode categorical columns ----
label_encoders = {}
cat_cols = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
for col in cat_cols:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col])
    label_encoders[col] = dict(zip(le.classes_, le.transform(le.classes_)))

print("\nEncoding maps:")
for col, mapping in label_encoders.items():
    print(f"  {col}: {mapping}")

# ---- 5. Feature engineering (useful derived fields for a credit model) ----
df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
df["LoanToIncomeRatio"] = df["LoanAmount"] * 1000 / (df["TotalIncome"] + 1)
df["EMI_Approx"] = (df["LoanAmount"] * 1000) / df["Loan_Amount_Term"]

# ---- 6. Normalize numeric columns (0-1 scaling) ----
scale_cols = ["Age", "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
              "TotalIncome", "LoanToIncomeRatio", "EMI_Approx", "Credit_Score"]
scaler = MinMaxScaler()
df_scaled = df.copy()
df_scaled[[c + "_norm" for c in scale_cols]] = scaler.fit_transform(df[scale_cols])

# ---- 7. Save clean dataset ----
df_scaled.to_csv(CLEAN_PATH, index=False)
print(f"\nClean dataset saved -> {CLEAN_PATH}")
print("Final shape:", df_scaled.shape)
