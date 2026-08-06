# Credit Risk Analysis System

An end-to-end data science capstone project: predicts whether a loan
applicant is likely to default and recommends **Approve / Review / Reject**.

## 📁 Project Structure

```
credit_risk_project/
├── data/
│   ├── generate_dataset.py     # Creates the synthetic raw dataset
│   ├── raw_loan_data.csv       # Raw data (with missing values & duplicates)
│   └── clean_loan_data.csv     # Cleaned, encoded, normalized data
├── notebooks/
│   ├── 01_preprocessing.py     # Module 1: Data cleaning & preprocessing
│   ├── 02_eda.py               # Module 2: Exploratory Data Analysis
│   ├── 03_model_training.py    # Module 3: ML model training & evaluation
│   └── 04_recommendation.py    # Module 5: Recommendation logic
├── models/
│   └── best_model.pkl          # Saved trained model (Random Forest)
├── dashboard/
│   └── app.py                  # Module 4+5: Streamlit dashboard
├── reports/
│   ├── *.png                   # EDA charts
│   ├── model_comparison.csv    # Accuracy/Precision/Recall/F1/AUC per model
│   └── feature_importance.csv  # Which features matter most
├── requirements.txt
└── README.md
```

## 🚀 How to Run This Yourself (step by step)

### 1. Install Python packages
```bash
pip install -r requirements.txt
```

### 2. Run the pipeline, in order
```bash
python data/generate_dataset.py        # Step 1: creates the dataset
python notebooks/01_preprocessing.py   # Step 2: cleans the data
python notebooks/02_eda.py             # Step 3: generates charts in reports/
python notebooks/03_model_training.py  # Step 4: trains & saves the model
python notebooks/04_recommendation.py  # Step 5: tests the recommendation logic
```

### 3. Launch the interactive dashboard
```bash
cd dashboard
streamlit run app.py
```
This opens a browser tab with:
- **Tab 1 — Score New Applicant**: fill a form for one customer, get an instant risk score + recommendation
- **Tab 2 — Portfolio Dashboard**: charts on the whole customer base (income, defaults, risk splits)
- **Tab 3 — Batch Scoring**: upload a CSV of many applicants, download results with predictions

## 🔄 Using the Real Kaggle Dataset Instead

This project currently uses a **synthetic dataset** built to match the real
structure (since this environment has no internet access to download from
Kaggle). To switch to real data:

1. Download the "Loan Prediction" or "Credit Risk" dataset from Kaggle
2. Rename columns to match: `Age, Gender, Married, Dependents, Education,
   Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount,
   Loan_Amount_Term, Credit_History, Credit_Score, Existing_Loans,
   Property_Area, Default`
3. Save it as `data/raw_loan_data.csv`
4. Re-run steps 2–5 above (skip step 1)

## 📊 Results Summary

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest ⭐ | 77.8% | 79.6% | 74.5% | 77.0% | 0.852 |
| Logistic Regression | 72.5% | 73.5% | 69.8% | 71.6% | 0.814 |
| Decision Tree | 74.2% | 75.1% | 71.8% | 73.4% | 0.796 |

**Top risk factors:** Credit Score, Loan-to-Income Ratio, Loan Amount, Applicant Income.

## 📝 What Each Module Teaches You (from the brief)

| Module | Skill |
|---|---|
| 1. Preprocessing | Data cleaning, handling missing values/duplicates |
| 2. EDA | Data visualization, pattern identification |
| 3. Model Training | Classification, train/test evaluation |
| 4. Dashboard | Streamlit dev, business reporting |
| 5. Recommendation | Turning ML output into a business decision |

## ⚠️ Scope (per project brief)
This intentionally avoids: deep learning, real banking integrations,
complex financial calculations, and large-scale cloud deployment — the
focus is a clean, functional, understandable prediction system.
