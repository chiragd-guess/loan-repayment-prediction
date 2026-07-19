import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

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
print("XGBoost model trained successfully.")

# --- SHAP explainer ---
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)  # shape: (num_samples, num_features)

# --- Compute mean absolute and mean SHAP values ---
mean_abs_shap = np.abs(shap_values).mean(axis=0)
mean_shap = shap_values.mean(axis=0)

shap_df = pd.DataFrame({
    "feature": X_test.columns,
    "mean_abs_shap": mean_abs_shap,
    "mean_shap": mean_shap
})

# --- Sort by mean absolute SHAP and take top 15 ---
top15_shap = shap_df.sort_values(by="mean_abs_shap", ascending=False).head(15)

# --- Bar graph with color based on direction ---
colors = ['green' if val > 0 else 'red' for val in top15_shap["mean_shap"]]

plt.figure(figsize=(10, 6))
plt.barh(top15_shap["feature"][::-1], top15_shap["mean_abs_shap"][::-1], color=colors[::-1])
plt.xlabel("Mean Absolute SHAP Value")
plt.title("Top 15 Features by SHAP Importance (Green=Increases repayment, Red=Decreases repayment)")
plt.tight_layout()
plt.show()

# --- Print table in aligned text format ---
print("\nTop 15 features by SHAP importance:\n")
for feat, val, mean_val in zip(top15_shap["feature"], top15_shap["mean_abs_shap"], top15_shap["mean_shap"]):
    direction = "+" if mean_val > 0 else "-"
    print(f"{feat:<25} {val:.6f} ({direction})")
