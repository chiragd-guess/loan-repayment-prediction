import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.calibration import calibration_curve

# -----------------------------
# 1. Load datasets
# -----------------------------
X_train = pd.read_csv("/Users/macair45/Loan_pred/X_train_pink.csv")
y_train = pd.read_csv("/Users/macair45/Loan_pred/y_train_pink.csv").squeeze()
X_test  = pd.read_csv("/Users/macair45/Loan_pred/X_test_pink.csv")
y_test  = pd.read_csv("/Users/macair45/Loan_pred/y_test_pink.csv").squeeze()

# Sensitive feature
feature = "SEX"
s_test = X_test[feature]

# -----------------------------
# 2. Load trained model
# -----------------------------
model = joblib.load("xgb_model_full.pkl")
y_proba = model.predict_proba(X_test)[:,1]

# -----------------------------
# 3. Optimize thresholds per group
# -----------------------------
best_thresholds = {}
target_di_range = (0.95, 0.97)  # keep DI in this range

for g in np.unique(s_test):
    idx = s_test == g
    best_thr = 0.5
    best_score = -np.inf
    for thr in np.linspace(0.2, 0.35, 50):  # small range around original thresholds
        y_pred_temp = (y_proba[idx] >= thr).astype(int)
        # TPR & FPR
        tn, fp, fn, tp = confusion_matrix(y_test[idx], y_pred_temp, labels=[0,1]).ravel()
        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)
        score = tpr - fpr  # balance metric
        # compute DI after assigning temp predictions
        temp_y_pred = np.zeros_like(y_test)
        temp_y_pred[idx] = y_pred_temp
        for other_g in np.unique(s_test):
            if other_g != g:
                temp_y_pred[s_test==other_g] = (y_proba[s_test==other_g] >= 0.25).astype(int)  # initial guess for other group
        group_sr = {grp: np.mean(temp_y_pred[s_test==grp]==1) for grp in np.unique(s_test)}
        di = group_sr[2] / (group_sr[1]+1e-12)  # define 1 as privileged, 2 as unprivileged
        if score > best_score and target_di_range[0] <= di <= target_di_range[1]:
            best_score = score
            best_thr = thr
    best_thresholds[g] = best_thr

print("Optimized thresholds:", best_thresholds)

# -----------------------------
# 4. Apply thresholds
# -----------------------------
y_pred = np.zeros_like(y_test)
for g in np.unique(s_test):
    idx = s_test == g
    y_pred[idx] = (y_proba[idx] >= best_thresholds[g]).astype(int)

# -----------------------------
# 5. Compute group-wise metrics
# -----------------------------
def group_metrics(y_true, y_pred, sensitive_vals):
    rows = []
    for g in np.unique(sensitive_vals):
        idx = (sensitive_vals == g)
        yt, yp = y_true[idx], y_pred[idx]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0,1]).ravel()
        tpr = tp / (tp+fn)
        fpr = fp / (fp+tn)
        rows.append({
            'group': g,
            'count': len(yt),
            'accuracy': accuracy_score(yt, yp),
            'precision': precision_score(yt, yp, zero_division=0),
            'recall': recall_score(yt, yp, zero_division=0),
            'f1': f1_score(yt, yp, zero_division=0),
            'selection_rate': np.mean(yp==1),
            'TPR': tpr,
            'FPR': fpr
        })
    return pd.DataFrame(rows).set_index("group")

df_metrics = group_metrics(y_test.values, y_pred, s_test.values)
print("\n===== Group Metrics =====")
print(df_metrics)

# -----------------------------
# 6. Disparate Impact
# -----------------------------
group_sr = {g: np.mean(y_pred[s_test==g]==1) for g in np.unique(s_test)}
privileged = 1
unprivileged = 2
di = group_sr[unprivileged] / (group_sr[privileged]+1e-12)
print("\nSelection rates by SEX:", group_sr)
print("Disparate Impact (unpriv / priv):", di)

# -----------------------------
# 7. Calibration plot
# -----------------------------
plt.figure(figsize=(8,6))
for g in np.unique(s_test):
    idx = s_test == g
    if idx.sum() < 20:
        continue
    prob_true, prob_pred = calibration_curve(y_test[idx], y_proba[idx], n_bins=10)
    plt.plot(prob_pred, prob_true, marker='o', label=f'SEX={g}')

plt.plot([0,1],[0,1], '--', color='black')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.title('Calibration by SEX')
plt.legend()
plt.show()

# -----------------------------
# 8. ROC curve
# -----------------------------
plt.figure(figsize=(8,6))
for g in np.unique(s_test):
    idx = s_test == g
    fpr_vals, tpr_vals, _ = roc_curve(y_test[idx], y_proba[idx])
    roc_auc = auc(fpr_vals, tpr_vals)
    print(f"SEX group {g} AUC: {roc_auc:.4f}")
    plt.plot(fpr_vals, tpr_vals, label=f'SEX {g} (AUC={roc_auc:.2f})')

plt.plot([0,1],[0,1], '--', color='black')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve by SEX')
plt.legend()
plt.show()
