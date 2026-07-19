import pandas as pd

# ----------------- UCI Credit Dataset -----------------
uci_path = "/Users/macair45/Downloads/Datasets/UCI_Credit_Card.xlsx"

# Load Excel file correctly
uci_df = pd.read_excel(uci_path)

# Check the real target column name if unsure
# print(uci_df.columns)

target_uci = 'dpnm'  # 1 = default, 0 = repaid (adjust if needed)

total_uci = len(uci_df)
positive_uci = uci_df[target_uci].sum()        # Defaults
negative_uci = total_uci - positive_uci       # Repaid

positive_uci_pct = positive_uci / total_uci * 100
negative_uci_pct = negative_uci / total_uci * 100

print("UCI Credit Dataset Stats:")
print(f"Total samples: {total_uci}")
print(f"Defaulted (1): {positive_uci} ({positive_uci_pct:.2f}%)")
print(f"Repaid (0): {negative_uci} ({negative_uci_pct:.2f}%)\n")

# ----------------- Lending Club Dataset -----------------
lc_path = '/Users/macair45/Downloads/Datasets/LendingClub.xlsx'
lc_df = pd.read_excel(lc_path)

# Clean column names
lc_df.columns = lc_df.columns.str.strip().str.lower()

# Target column already binary
target_lc = 'loan status'  # 1 = Fully Paid, 0 = Charged Off

total_lc = len(lc_df)
positive_lc = lc_df[target_lc].sum()           # Fully Paid
negative_lc = total_lc - positive_lc          # Charged Off

positive_lc_pct = positive_lc / total_lc * 100
negative_lc_pct = negative_lc / total_lc * 100

print("Lending Club Dataset Stats:")
print(f"Total samples: {total_lc}")
print(f"Fully Paid (1): {positive_lc} ({positive_lc_pct:.2f}%)")
print(f"Charged Off (0): {negative_lc} ({negative_lc_pct:.2f}%)")
