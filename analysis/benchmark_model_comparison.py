# --- Imports ---
import pandas as pd
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, brier_score_loss, roc_auc_score

# --- Paths ---
X_train_path = "/Users/macair45/Loan_pred/X_train_lc.csv"
X_test_path  = "/Users/macair45/Loan_pred/X_test_lc.csv"
y_train_path = "/Users/macair45/Loan_pred/y_train_lc.csv"
y_test_path  = "/Users/macair45/Loan_pred/y_test_lc.csv"


# --- Load datasets ---
X_train = pd.read_csv(X_train_path, index_col=0)
X_test  = pd.read_csv(X_test_path, index_col=0)
y_train = pd.read_csv(y_train_path).squeeze().replace({"Fully Paid":1, "Charged Off":0}).astype(int)
y_test  = pd.read_csv(y_test_path).squeeze().replace({"Fully Paid":1, "Charged Off":0}).astype(int)

print(f"Datasets loaded: X_train={X_train.shape}, X_test={X_test.shape}")

# --- Feature scaling (needed for LR, helps others too) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

leak_cols = [
    'last_pymnt_d',
    'last_pymnt_amnt',
    'total_pymnt',
    'recoveries',
    'collection_recovery_fee'
]

X_train = X_train.drop(columns=[col for col in leak_cols if col in X_train.columns])
X_test  = X_test.drop(columns=[col for col in leak_cols if col in X_test.columns])

# --- Models ---
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42
    )
}

# --- Store results ---
results = []

# --- Train & Evaluate ---
for name, model in models.items():
    print(f"\n=== Training {name} ===")
    
    model.fit(X_train_scaled, y_train)
    
    y_prob = model.predict_proba(X_test_scaled)[:,1]
    y_pred = (y_prob >= 0.5).astype(int)
    
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    
    print(f"{name} Accuracy: {acc*100:.2f}%")
    print(f"{name} AUC: {auc:.4f}")
    print(f"{name} Brier Score: {brier:.5f}")
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "AUC": auc,
        "Brier": brier
    })

# --- Results Table ---
results_df = pd.DataFrame(results)

print("\n=== FINAL COMPARISON TABLE ===")
print(results_df)

import numpy as np
from sklearn.metrics import roc_auc_score

# Shuffle labels
y_train_shuffled = np.random.permutation(y_train)

model.fit(X_train_scaled, y_train_shuffled)
y_prob = model.predict_proba(X_test_scaled)[:,1]

auc = roc_auc_score(y_test, y_prob)
print("AUC with shuffled labels:", auc)