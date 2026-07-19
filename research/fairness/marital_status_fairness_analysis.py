import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.calibration import calibration_curve

# -----------------------------
# 1. Load split datasets
# -----------------------------
X_train = pd.read_csv("X_train_pink.csv")
X_test = pd.read_csv("X_test_pink.csv")
y_train = pd.read_csv("y_train_pink.csv").squeeze()
y_test = pd.read_csv("y_test_pink.csv").squeeze()

# -----------------------------
# 2. Prepare Marriage Groups
# -----------------------------
mar_map = {1: 'Married', 2: 'Single', 3: 'Other'}
X_test['MARRIAGE_GROUP'] = X_test['MARRIAGE'].map(mar_map)

# Keep only Married and Single
valid_idx = X_test['MARRIAGE_GROUP'].isin(['Married', 'Single'])
X_test = X_test[valid_idx].reset_index(drop=True)
y_test = y_test[valid_idx].reset_index(drop=True)
groups = X_test['MARRIAGE_GROUP']

# -----------------------------
# 3. Load trained model
# -----------------------------
model = joblib.load("xgb_model_full.pkl")
y_proba = model.predict_proba(X_test.drop(columns=['MARRIAGE_GROUP'], errors='ignore'))[:,1]

# -----------------------------
# 4. Helper functions
# -----------------------------
def apply_group_thresholds(y_proba, thresholds, groups):
    y_pred_adj = np.zeros_like(y_proba)
    for g, th in thresholds.items():
        idx = (groups == g)
        y_pred_adj[idx] = (y_proba[idx] >= th).astype(int)
    return y_pred_adj

def group_metrics(y_true, y_pred, y_proba, groups):
    rows = []
    for g in np.unique(groups):
        idx = (groups == g)
        yt, yp, yp_prob = y_true[idx], y_pred[idx], y_proba[idx]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0,1]).ravel()
        tpr = tp / (tp+fn) if (tp+fn)>0 else np.nan
        fpr = fp / (fp+tn) if (fp+tn)>0 else np.nan
        roc_auc = auc(*roc_curve(yt, yp_prob)[0:2])
        rows.append({
            'count': len(yt),
            'accuracy': accuracy_score(yt, yp),
            'precision': precision_score(yt, yp, zero_division=0),
            'recall': recall_score(yt, yp, zero_division=0),
            'f1': f1_score(yt, yp, zero_division=0),
            'selection_rate': np.mean(yp==1),
            'TPR': tpr,
            'FPR': fpr,
            'AUC': roc_auc
        })
    return pd.DataFrame(rows, index=np.unique(groups))

# -----------------------------
# 5. Compute group-specific thresholds
# -----------------------------
thresholds = {}
for g in np.unique(groups):
    idx = (groups == g)
    best_f1 = 0
    best_th = 0.5
    for th in np.linspace(0.1, 0.9, 50):
        y_pred_temp = (y_proba[idx] >= th).astype(int)
        f1 = f1_score(y_test[idx], y_pred_temp, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    thresholds[g] = best_th

# -----------------------------
# 6. Apply thresholds
# -----------------------------
y_pred = apply_group_thresholds(y_proba, thresholds, groups)

# -----------------------------
# 7. Compute metrics & fairness
# -----------------------------
gm = group_metrics(y_test.values, y_pred, y_proba, groups.values)

# Selection rates & Disparate Impact
sr = pd.Series({g: np.mean(y_pred[groups==g]==1) for g in np.unique(groups)})
priv = sr.idxmax()
unpriv = sr.idxmin()
di = sr[unpriv] / (sr[priv]+1e-12)

# Add fairness columns
gm['Privileged'] = priv
gm['Unprivileged'] = unpriv
gm['Disparate_Impact'] = round(di,3)

# -----------------------------
# 8. Display final table
# -----------------------------
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', '{:.6f}'.format)

print("===== Final Overall Report Table: Marriage Group =====")
print(gm)

print("\nSelection Rates by Marriage Group:")
print(sr.to_frame(name='Selection Rate'))
print(f"\nPrivileged group: {priv}")
print(f"Unprivileged group: {unpriv}")
print(f"Disparate Impact (unpriv / priv): {di:.3f}")

# -----------------------------
# 9. ROC Curve per group (smooth using probabilities)
# -----------------------------
plt.figure(figsize=(7,6))
for g in np.unique(groups):
    idx = (groups == g)
    fpr_vals, tpr_vals, _ = roc_curve(y_test[idx], y_proba[groups==g])
    roc_auc = auc(fpr_vals, tpr_vals)
    plt.plot(fpr_vals, tpr_vals, label=f"{g} (AUC={roc_auc:.3f})", linewidth=2)

plt.plot([0,1],[0,1],'--', color='black', linewidth=1.5, label='Random Classifier')
plt.xlim([0,1])
plt.ylim([0,1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve by Marriage Group (Smooth)")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# 10. Calibration plot per group
# -----------------------------
plt.figure(figsize=(7,6))
for g in np.unique(groups):
    idx = (groups == g)
    prob_true, prob_pred = calibration_curve(y_test[idx], y_proba[groups==g], n_bins=10)
    plt.plot(prob_pred, prob_true, marker='o', linestyle='-', label=f"{g}", linewidth=2)

plt.plot([0,1],[0,1],'--', color='black', linewidth=1.5, label='Perfect Calibration')
plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of positives")
plt.title("Calibration Curve by Marriage Group")
plt.legend()
plt.grid(True)
plt.show()
