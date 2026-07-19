import numpy as np
import pandas as pd
import joblib

# -----------------------------
# 1. Load data & model
# -----------------------------
X_train = pd.read_csv("/Users/macair45/Downloads/X_train_pink.csv")
X_test  = pd.read_csv("/Users/macair45/Downloads/X_test_pink.csv")
y_test  = pd.read_csv("/Users/macair45/Downloads/y_test_pink.csv").squeeze()
model   = joblib.load("xgb_model_full.pkl")

# clean column names
X_test.columns = X_test.columns.str.strip()
feature_cols = X_test.columns.tolist()

# -----------------------------
# 2. Demographics & modifications
# -----------------------------
demog_features = ["AGE", "EDUCATION", "SEX", "MARRIAGE"]
modifications = {
    "AGE": [30, 40, 50, 60],
    "EDUCATION": [1, 2, 3],
    "SEX": [1, 2],
    "MARRIAGE": [1, 2, 3]
}

# -----------------------------
# 3. Age group label
# -----------------------------
def age_group_label(age):
    if age < 30:
        return f"{age} (<30)"
    elif age < 40:
        return f"{age} (30-39)"
    elif age < 50:
        return f"{age} (40-49)"
    else:
        return f"{age} (50+)"

# -----------------------------
# 4. Pick representative borrower
# -----------------------------
def pick_borrower(X, y, target_prob, target_class):
    probs = model.predict_proba(X.values)[:,1]
    candidates = X[y == target_class].copy()
    candidates["prob"] = probs[candidates.index]
    idx = (candidates["prob"] - target_prob).abs().idxmin()
    return candidates.loc[idx]

# -----------------------------
# 5. Generate full sensitivity table
# -----------------------------
def sensitivity_table(row, y_val):
    rows = []
    original = row.copy()
    original_prob = model.predict_proba(original[feature_cols].values.reshape(1,-1))[:,1][0]
    original_class = int(original_prob >= 0.5)

    for feature in demog_features:
        for new_val in modifications[feature]:
            if row[feature] == new_val:
                continue
            # skip AGE < 30
            if feature == "AGE" and row[feature] < 30:
                continue

            modified = original.copy()
            modified[feature] = new_val
            new_prob = model.predict_proba(modified[feature_cols].values.reshape(1,-1))[:,1][0]
            new_class = int(new_prob >= 0.5)
            delta_prob = new_prob - original_prob
            flip = "Yes" if new_class != original_class else "No"

            orig_value = age_group_label(row[feature]) if feature=="AGE" else row[feature]

            rows.append({
                "Feature Changed": feature,
                "Original Value": orig_value,
                "New Value": new_val,
                "Original Prob (Repay)": round(original_prob,3),
                "New Prob (Repay)": round(new_prob,3),
                "Predicted Class": original_class,
                "Correct Prediction": "Yes",
                "Δ Prob": round(delta_prob,3),
                "Prediction Flip": flip,
                "Actual Outcome": y_val
            })

    return pd.DataFrame(rows)

# -----------------------------
# 6. Pick borrowers
# -----------------------------
borrower_0 = pick_borrower(X_test.copy(), y_test, target_prob=0.15, target_class=0)
borrower_1 = pick_borrower(X_test.copy(), y_test, target_prob=0.9,  target_class=1)

# -----------------------------
# 7. Generate full tables
# -----------------------------
table_0 = sensitivity_table(borrower_0, y_val=0)
table_1 = sensitivity_table(borrower_1, y_val=1)

print("\n===== Defaulting Borrower (y=0) =====")
print(table_0.to_string(index=False))

print("\n===== Repaying Borrower (y=1) =====")
print(table_1.to_string(index=False))

# -----------------------------
# 8. Demographics legend
# -----------------------------
print("\nDemographics Legend:")
print("SEX: Gender (1=male, 2=female)")
print("EDUCATION: (1=graduate school, 2=university, 3=high school)")
print("MARRIAGE: Marital status (1=married, 2=single, 3=others)")
print("AGE: Age in years")
