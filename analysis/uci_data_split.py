import pandas as pd
from sklearn.model_selection import train_test_split

# -----------------------------
# 1. Load UCI Credit Card Dataset
# -----------------------------
uci_path = "/Users/macair45/Downloads/Datasets/UCI_Credit_Card.xlsx"
uci_df = pd.read_excel(uci_path)

# Target column
target_uci = "default.payment.next.month"
if target_uci not in uci_df.columns:
    raise ValueError(f"Target column '{target_uci}' not found in dataset.")

# Features & target
X_uci = uci_df.drop(target_uci, axis=1)
y_uci = uci_df[target_uci]

# Convert datetime columns to numeric (if any)
for col in X_uci.select_dtypes(include='datetime64[ns]').columns:
    X_uci[col] = X_uci[col].astype('int64')

# One-hot encode categorical variables
X_uci = pd.get_dummies(X_uci, drop_first=True)

# Drop constant columns (no variance)
constant_cols = [col for col in X_uci.columns if X_uci[col].nunique() <= 1]
if constant_cols:
    X_uci = X_uci.drop(columns=constant_cols)

# Handle missing values (fill with median for numeric)
X_uci = X_uci.fillna(X_uci.median(numeric_only=True))

# -----------------------------
# 2. Train-Test Split (70:30)
# -----------------------------
X_train_uci, X_test_uci, y_train_uci, y_test_uci = train_test_split(
    X_uci, y_uci, test_size=0.3, random_state=42
)

# -----------------------------
# 3. Save the splits to CSV
# -----------------------------
X_train_uci.to_csv("X_train_uci.csv", index=False)
X_test_uci.to_csv("X_test_uci.csv", index=False)
y_train_uci.to_csv("y_train_uci.csv", index=False)
y_test_uci.to_csv("y_test_uci.csv", index=False)

print("UCI Credit Card train/test splits saved successfully!")
