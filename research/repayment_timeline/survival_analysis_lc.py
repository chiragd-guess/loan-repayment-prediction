import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Load Data
# -----------------------------
X_train = pd.read_csv("/Users/macair45/Loan_pred/X_train_lc.csv", index_col=None)
X_test  = pd.read_csv("/Users/macair45/Loan_pred/X_test_lc.csv", index_col=None)
y_train = pd.read_csv("/Users/macair45/Loan_pred/y_train_lc.csv").squeeze()
y_test  = pd.read_csv("/Users/macair45/Loan_pred/y_test_lc.csv").squeeze()

# Reset indices
X_train = X_train.reset_index(drop=True)
X_test  = X_test.reset_index(drop=True)
y_train = y_train.reset_index(drop=True)
y_test  = y_test.reset_index(drop=True)

# Encode target
y_train = y_train.replace({"Fully Paid": 1, "Charged Off": 0}).astype(int)
y_test  = y_test.replace({"Fully Paid": 1, "Charged Off": 0}).astype(int)

# -----------------------------
# Keep unscaled copies
# -----------------------------
unscaled_train = X_train.copy()
unscaled_test  = X_test.copy()

# -----------------------------
# Convert date columns
# -----------------------------
date_cols = ["issue_d", "last_pymnt_d", "last_credit_pull_d", "earliest_cr_line"]
for df in [X_train, X_test]:
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

# -----------------------------
# Compute survival time for training
# -----------------------------
train_df = X_train.copy()
train_df["T"] = ((train_df["last_pymnt_d"] - train_df["issue_d"]).dt.days / 30).clip(lower=1)
train_df["event"] = y_train

# Test df
test_df = X_test.copy()
test_df["event"] = y_test  # T not needed for prediction

# -----------------------------
# Feature engineering from dates (safe)
# -----------------------------
# Feature engineering from dates (safe)
# -----------------------------
for df in [train_df, test_df, unscaled_test]:
    for col in date_cols:
        if col in df.columns:
            # Ensure column is datetime
            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col], errors="coerce")
            # Only create _year/_month if column has datetime type
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[f"{col}_year"] = df[col].dt.year.fillna(0).astype(int)
                df[f"{col}_month"] = df[col].dt.month.fillna(0).astype(int)
    # Drop original date columns **only in train/test**, not unscaled_test
    if df is not unscaled_test:
        for col in date_cols:
            if col in df.columns:
                df.drop(columns=[col], inplace=True)


# -----------------------------
# Drop low-variance columns
# -----------------------------
low_var_cols = [c for c in train_df.columns if train_df[c].var() < 1e-5]
for df in [train_df, test_df]:
    df.drop(columns=[c for c in low_var_cols if c in df.columns], inplace=True)

# -----------------------------
# Fill missing values
# -----------------------------
for df in [train_df, test_df]:
    df.fillna(0, inplace=True)

# -----------------------------
# Scale numeric features
# -----------------------------
features = train_df.columns.drop(["T", "event"])
scaler = StandardScaler()
train_df[features] = scaler.fit_transform(train_df[features])
test_df[features] = scaler.transform(test_df[features])

# -----------------------------
# Fit Cox Proportional Hazards Model
# -----------------------------
cph = CoxPHFitter(penalizer=0.1)
cph.fit(train_df, duration_col="T", event_col="event")

# -----------------------------
# Evaluate model with concordance index
# -----------------------------
pred_train = cph.predict_partial_hazard(train_df[features])
train_cindex = concordance_index(train_df["T"], -pred_train, train_df["event"])
print(f"C-index (Train): {train_cindex:.4f}")

## -----------------------------
# Predict 90% repayment time for defaulters (unscaled display)
# -----------------------------
quantile = 0.9
n_samples = 50

# Select defaulters in test set
defaulters_idx = test_df[test_df["event"] == 0].head(n_samples).index

# Use unscaled test df for display
defaulters_display = unscaled_test.loc[defaulters_idx].copy()

# Make sure date features exist in unscaled test
for col in ["issue_d", "last_credit_pull_d"]:
    if col in defaulters_display.columns:
        defaulters_display[f"{col}_year"] = pd.to_datetime(defaulters_display[col], errors="coerce").dt.year.fillna(0).astype(int)
        defaulters_display[f"{col}_month"] = pd.to_datetime(defaulters_display[col], errors="coerce").dt.month.fillna(0).astype(int)

# Predict 90% repayment months using scaled features
pred_list = []
for i in defaulters_idx:
    pred = cph.predict_percentile(test_df.loc[[i]][features], p=quantile)
    pred_list.append(pred.iloc[0] if hasattr(pred, "iloc") else pred)

# Add prediction to unscaled display
defaulters_display["pred_90pct_months"] = pred_list



# Columns you want to display
display_cols = ["loan", "last_fico_range_high", "term", "dti",
                "issue_d_month", "last_pymnt_d", "pred_90pct_months", 
                "annual_inc", "int_rate", "earliest_cr_line"]

# Make sure only columns that exist in the dataframe are used
display_cols = [col for col in display_cols if col in defaulters_display.columns]

print("\n✅ Predicted 90% repayment time (months) for defaulters (unscaled):\n")
print(defaulters_display[display_cols].reset_index(drop=True))

