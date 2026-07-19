import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# -----------------------
# Load Data
# -----------------------
df = pd.read_csv("/Users/macair45/Loan_pred/pink.csv")

# -----------------------
# Features & Target
# -----------------------
X = df.drop(columns=["ID", "dpnm"])
y = df["dpnm"]

# -----------------------
# Train-Test Split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------
# Train Model
# -----------------------
model = XGBClassifier()
model.fit(X_train, y_train)

# -----------------------
# SHAP
# -----------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, list):
    shap_values = shap_values[1]

mean_abs_shap = np.abs(shap_values).mean(axis=0)
mean_shap = shap_values.mean(axis=0)

shap_df = pd.DataFrame({
    "feature": X_test.columns,
    "mean_abs_shap": mean_abs_shap,
    "mean_shap": mean_shap
})

# -----------------------
# 🔥 Filter Only 4 Features
# -----------------------
selected = shap_df[
    shap_df["feature"].isin(["AGE", "SEX", "MARRIAGE", "EDUCATION"])
]

selected = selected.sort_values(by="mean_abs_shap", ascending=True)

# -----------------------
# Plot Only Those 4
# -----------------------
colors = [
    "red" if val > 0 else "green"
    for val in selected["mean_shap"]
]

plt.figure(figsize=(8, 6))
plt.barh(selected["feature"], selected["mean_abs_shap"], color=colors)

plt.xlabel("Mean Absolute SHAP Value")
plt.title("SHAP Importance (Age, Sex, Marriage, Education)")
plt.tight_layout()
plt.show()

# -----------------------
# Print Table
# -----------------------
print("\nSelected Features")
print("-" * 40)
print(f"{'Feature':<15} {'Mean Abs SHAP':<15} Direction")
print("-" * 40)

for feat, val, mean_val in zip(
    selected["feature"],
    selected["mean_abs_shap"],
    selected["mean_shap"]
):
    direction = "↑ Default" if mean_val > 0 else "↓ Default"
    print(f"{feat:<15} {val:<15.6f} {direction}")