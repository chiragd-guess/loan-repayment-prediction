import pandas as pd
from sklearn.model_selection import train_test_split

# -----------------------------
# 1. Load LendingClub Dataset
# -----------------------------
lendingclub_path = "/Users/macair45/Downloads/Datasets/LendingClub.xlsx"
lending_df = pd.read_excel(lendingclub_path)

# Convert 'term' column if it exists
if 'term' in lending_df.columns:
    lending_df['term'] = lending_df['term'].str.strip().str.replace(' months', '').astype(int)

# Target column
target_lending = "Loan status"
if target_lending not in lending_df.columns:
    raise ValueError(f"Target column '{target_lending}' not found in dataset.")

# Features & target
X_lending = lending_df.drop(target_lending, axis=1)
y_lending = lending_df[target_lending]

# Convert datetime columns to numeric
for col in X_lending.select_dtypes(include='datetime64[ns]').columns:
    X_lending[col] = X_lending[col].astype('int64')  # nanoseconds since 1970

# One-hot encode categorical variables
X_lending = pd.get_dummies(X_lending, drop_first=True)

# Drop constant columns (no variance)
constant_cols = [col for col in X_lending.columns if X_lending[col].nunique() <= 1]
if constant_cols:
    X_lending = X_lending.drop(columns=constant_cols)

# Handle missing values (fill with median for numeric)
X_lending = X_lending.fillna(X_lending.median(numeric_only=True))

# -----------------------------
# 2. Train-Test Split
# -----------------------------
# Fixed split for reproducibility
X_train_lc, X_test_lc, y_train_lc, y_test_lc = train_test_split(
    X_lending, y_lending, test_size=0.3, random_state=42
)

# -----------------------------
# 3. Save the splits to CSV
# -----------------------------
X_train_lc.to_csv("X_train_lc.csv", index=False)
X_test_lc.to_csv("X_test_lc.csv", index=False)
y_train_lc.to_csv("y_train_lc.csv", index=False)
y_test_lc.to_csv("y_test_lc.csv", index=False)

print("LendingClub train/test splits saved successfully!")
