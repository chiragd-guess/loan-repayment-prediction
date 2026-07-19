import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import shap

# --- Paths ---
X_train_path = "/Users/macair45/Loan_pred/X_train_lc.csv"
X_test_path  = "/Users/macair45/Loan_pred/X_test_lc.csv"
y_train_path = "/Users/macair45/Loan_pred/y_train_lc.csv"
y_test_path  = "/Users/macair45/Loan_pred/y_test_lc.csv"

# --- Load datasets ---
X_train = pd.read_csv(X_train_path, index_col=0)
X_test  = pd.read_csv(X_test_path, index_col=0)
y_train = pd.read_csv(y_train_path).squeeze()
y_test  = pd.read_csv(y_test_path).squeeze()

# --- Encode target ---
y_train = y_train.replace({"Fully Paid": 1, "Charged Off": 0}).astype(int)
y_test  = y_test.replace({"Fully Paid": 1, "Charged Off": 0}).astype(int)

# --- Rename 'loan' to 'loan_amt' ---
for df in [X_train, X_test]:
    if "loan" in df.columns:
        df.rename(columns={"loan": "loan_amt"}, inplace=True)

# --- Convert all features to numeric ---
X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
X_test  = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)

print("Train/Test datasets loaded and numeric.")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# --- Train XGBClassifier ---
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
model.fit(X_train, y_train)
print("Model trained successfully.")

# --- Predictions ---
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

X_test_copy = X_test.copy()
X_test_copy["prob"] = y_prob
X_test_copy["pred"] = y_pred

# --- Select samples: 2 high-prob repayment, 2 likely defaults ---
repay_samples = X_test_copy[X_test_copy["prob"] >= 0.9].head(2)
default_samples = X_test_copy[X_test_copy["prob"] <= 0.1].head(2)
samples = pd.concat([repay_samples, default_samples])

# --- Helper: Convert numeric dates to readable format ---
def format_date(val):
    try:
        if pd.notnull(val) and abs(val) > 1e10:
            return pd.to_datetime(val, unit='ns').date()
        return val
    except:
        return val

# --- SHAP explainer ---
explainer = shap.TreeExplainer(model)
print("\nGenerating SHAP explanations for 4 sample borrowers...\n")

# --- Generate explanations ---
for i, (idx, row) in enumerate(samples.iterrows()):
    sample = row.drop(["prob", "pred"])
    prob = row["prob"]
    pred = int(row["pred"])

    shap_values = explainer(pd.DataFrame([sample], columns=X_test.columns)).values[0]
    shap_pairs = list(zip(sample.index, shap_values))
    shap_pairs.sort(key=lambda x: abs(x[1]), reverse=True)

    # Verdict
    if prob >= 0.9:
        verdict = "Likely to repay"
    elif prob <= 0.1:
        verdict = "Will likely not pay"
    else:
        verdict = "Medium risk"

    # Display
    loan_amt = sample.get("loan_amt", "N/A")
    print(f"Sample {i} prediction: Loan={loan_amt} with probability={prob:.4f} → {verdict}")
    print("--- Top contributing features ---")
    for feat, val in shap_pairs[:6]:
        direction = "increases likelihood of repayment" if val > 0 else "decreases likelihood of repayment"
        value = sample[feat]
        if feat in ["last_pymnt_d", "earliest_cr_line", "last_credit_pull_d", "issue_d"]:
            value = format_date(value)
        print(f"- {feat} = {value}: {direction} (SHAP={val:.3f})")
    print()

