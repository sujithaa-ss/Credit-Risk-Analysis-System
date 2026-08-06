"""
03_model_training.py  -->  MODULE 3: Credit Risk Prediction Model
---------------------------------------------------------------------
Trains 3 classification models (as suggested in the project brief):
  - Logistic Regression
  - Decision Tree
  - Random Forest
Evaluates each on Accuracy, Precision, Recall, F1, ROC-AUC,
picks the best one, and saves it to models/best_model.pkl
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "clean_loan_data.csv"))

# ---- Select features for the model ----
FEATURES = [
    "Age", "Gender_enc", "Married_enc", "Dependents", "Education_enc",
    "Self_Employed_enc", "ApplicantIncome", "CoapplicantIncome",
    "LoanAmount", "Loan_Amount_Term", "Credit_History", "Credit_Score",
    "Existing_Loans", "Property_Area_enc", "TotalIncome",
    "LoanToIncomeRatio", "EMI_Approx"
]
TARGET = "Default"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
}

results = []
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                     "Recall": rec, "F1": f1, "ROC_AUC": auc})
    trained_models[name] = model

    print(f"\n=== {name} ===")
    print(classification_report(y_test, preds, target_names=["Low Risk", "High Risk"]))

results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
print("\n===== MODEL COMPARISON =====")
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]
print(f"\nBest model selected: {best_name}")

# Create folders if they don't exist
os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "reports"), exist_ok=True)

# Save best model
joblib.dump(
    {
        "model": best_model,
        "features": FEATURES,
        "name": best_name,
    },
    os.path.join(PROJECT_ROOT, "models", "best_model.pkl")
)

# Save model comparison
results_df.to_csv(
    os.path.join(PROJECT_ROOT, "reports", "model_comparison.csv"),
    index=False
)

# Save feature importance
if hasattr(best_model, "feature_importances_"):
    importance = pd.Series(
        best_model.feature_importances_,
        index=FEATURES
    ).sort_values(ascending=False)

    importance.to_csv(
        os.path.join(PROJECT_ROOT, "reports", "feature_importance.csv")
    )

print("\nModel saved -> models/best_model.pkl")
