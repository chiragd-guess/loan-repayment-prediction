import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb
import joblib

# -----------------------------
# 1. LendingClub Dataset
# -----------------------------
lending_path = "/Users/macair45/Downloads/Datasets/LendingClub.xlsx"
lending_df = pd.read_excel(lending_path)

# Convert 'term' column if it exists
if 'term' in lending_df.columns:
    lending_df['term'] = lending_df['term'].str.strip().str.replace(' months', '').astype(int)

target_lc = "Loan status"
X_lc = lending_df.drop(target_lc, axis=1)
y_lc = lending_df[target_lc]

# Convert datetime columns to numeric
for col in X_lc.select_dtypes(include='datetime64[ns]').columns:
    X_lc[col] = X_lc[col].astype('int64')

# One-hot encode categoricals
X_lc = pd.get_dummies(X_lc, drop_first=True)

# Drop constant columns
X_lc = X_lc.loc[:, X_lc.nunique() > 1]

# Handle missing values
X_lc = X_lc.fillna(X_lc.median(numeric_only=True))

# Clean column names for XGBoost
X_lc.columns = X_lc.columns.str.replace(r'[^0-9a-zA-Z_]', '_', regex=True)

# Train-test split (70:30)
X_train_lc, X_test_lc, y_train_lc, y_test_lc = train_test_split(
    X_lc, y_lc, test_size=0.3, random_state=42
)

# Save splits
X_train_lc.to_csv("X_train_lc.csv", index=False)
X_test_lc.to_csv("X_test_lc.csv", index=False)
y_train_lc.to_csv("y_train_lc.csv", index=False)
y_test_lc.to_csv("y_test_lc.csv", index=False)

# Train XGBoost
model_lc = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)
model_lc.fit(X_train_lc, y_train_lc)

# Save model
joblib.dump(model_lc, "xgb_model_lendingclub.pkl")
print("LendingClub model trained and saved successfully!")

# -----------------------------
# 2. UCI Credit Card Dataset
# -----------------------------
uci_path = "/Users/macair45/Downloads/Datasets/UCI_Credit_Card.xlsx"
uci_df = pd.read_excel(uci_path)

target_uci = "default.payment.next.month"
X_uci = uci_df.drop(target_uci, axis=1)
y_uci = uci_df[target_uci]

# Convert datetime columns (if any)
for col in X_uci.select_dtypes(include='datetime64[ns]').columns:
    X_uci[col] = X_uci[col].astype('int64')

# One-hot encode categoricals
X_uci = pd.get_dummies(X_uci, drop_first=True)

# Drop constant columns
X_uci = X_uci.loc[:, X_uci.nunique() > 1]

# Handle missing values
X_uci = X_uci.fillna(X_uci.median(numeric_only=True))

# Clean column names
X_uci.columns = X_uci.columns.str.replace(r'[^0-9a-zA-Z_]', '_', regex=True)

# Train-test split (70:30)
X_train_uci, X_test_uci, y_train_uci, y_test_uci = train_test_split(
    X_uci, y_uci, test_size=0.3, random_state=42
)

# Save splits
X_train_uci.to_csv("X_train_uci.csv", index=False)
X_test_uci.to_csv("X_test_uci.csv", index=False)
y_train_uci.to_csv("y_train_uci.csv", index=False)
y_test_uci.to_csv("y_test_uci.csv", index=False)

# Train XGBoost
model_uci = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)
model_uci.fit(X_train_uci, y_train_uci)

# Save model
joblib.dump(model_uci, "xgb_model_uci.pkl")
print("UCI Credit Card model trained and saved successfully!")
