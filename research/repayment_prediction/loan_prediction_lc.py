import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# --- Paths ---
X_train_path = "/Users/macair45/Loan_pred/X_train_lc.csv"
X_test_path  = "/Users/macair45/Loan_pred/X_test_lc.csv"
y_train_path = "/Users/macair45/Loan_pred/y_train_lc.csv"
y_test_path  = "/Users/macair45/Loan_pred/y_test_lc.csv"
model_path   = "/Users/macair45/Loan_pred/xgb_model_lendingclub.pkl"

# --- Load features ---
X_train = pd.read_csv(X_train_path, index_col=0)
X_test  = pd.read_csv(X_test_path, index_col=0)

# --- Load labels safely ---
y_train = pd.read_csv(y_train_path).squeeze()  # handles single column
y_test  = pd.read_csv(y_test_path).squeeze()

# --- Convert to 0/1 ---
y_train = y_train.replace({"Fully Paid":1, "Charged Off":0}).astype(int)
y_test  = y_test.replace({"Fully Paid":1, "Charged Off":0}).astype(int)

print("Train/Test datasets loaded successfully!")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")

# --- Load trained XGBoost model ---
try:
    model = joblib.load(model_path)
    print("Trained XGBoost model loaded successfully!")
except FileNotFoundError:
    print(f"Model file not found at {model_path}. Please train & save the model first.")
    exit()

# --- Align features ---
# Add missing columns and reorder to match model
missing_train = [col for col in model.feature_names_in_ if col not in X_train.columns]
missing_test  = [col for col in model.feature_names_in_ if col not in X_test.columns]

for col in missing_train:
    X_train[col] = 0
for col in missing_test:
    X_test[col] = 0

# Reorder columns to match model
X_train = X_train[model.feature_names_in_]
X_test = X_test[model.feature_names_in_]

print("Feature alignment done.")
print(f"X_train now has {X_train.shape[1]} features, X_test now has {X_test.shape[1]} features.")

# --- Predictions ---
y_prob = model.predict_proba(X_test)[:, 1] * 100
X_test_copy = X_test.copy()
X_test_copy['repayment_prob_%'] = y_prob
X_test_copy['predicted_class'] = (y_prob >= 50).astype(int)
X_test_copy['actual'] = y_test.values

# --- Top 3 predicted to repay/default ---
true_preds = X_test_copy[X_test_copy['predicted_class']==1].sort_values(
    by='repayment_prob_%', ascending=False).head(3)
false_preds = X_test_copy[X_test_copy['predicted_class']==0].sort_values(
    by='repayment_prob_%', ascending=True).head(3)

print("\n=== 3 Borrowers Predicted to Repay ===")
print(true_preds[['repayment_prob_%','predicted_class','actual']])

print("\n=== 3 Borrowers Predicted to Default ===")
print(false_preds[['repayment_prob_%','predicted_class','actual']])

# --- Overall metrics ---
accuracy = accuracy_score(y_test, X_test_copy['predicted_class'])
print(f"\nOverall Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, X_test_copy['predicted_class']))

