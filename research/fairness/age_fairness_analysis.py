import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.calibration import calibration_curve

# -----------------------------
# 1. Load pre-split datasets
# -----------------------------
X_train = pd.read_csv("/Users/macair45/Loan_pred/X_train_pink.csv")
y_train = pd.read_csv("/Users/macair45/Loan_pred/y_train_pink.csv").squeeze()
X_test  = pd.read_csv("/Users/macair45/Loan_pred/X_test_pink.csv")
y_test  = pd.read_csv("/Users/macair45/Loan_pred/y_test_pink.csv").squeeze()

# -----------------------------
# 2. Define AGE_GROUPS
# -----------------------------
bins = [0, 29, 39, 49, 100]
labels = ["<30", "30-39", "40-49", "50+"]
groups = pd.cut(X_test['AGE'], bins=bins, labels=labels, right=True)

# -----------------------------
# 3. Load existing XGBoost model
# -----------------------------
model = joblib.load("xgb_model_full.pkl")
y_proba = model.predict_proba(X_test)[:,1]

# -----------------------------
# 4. Helper functions
# -----------------------------
def apply_group_thresholds(y_proba, thresholds, groups):
    y_pred_adj = np.zeros_like(y_proba)
    for g, th in thresholds.items():
        idx = (groups == g)
        y_pred_adj[idx] = (y_proba[idx] >= th).astype(int)
    return y_pred_adj

def group_metrics(y_true, y_pred, groups):
    rows = []
    for g in np.unique(groups):
        idx = (groups == g)
        yt, yp = y_true[idx], y_pred[idx]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0,1]).ravel()
        rows.append({
            'group': g,
            'count': len(yt),
            'accuracy': accuracy_score(yt, yp),
            'precision': precision_score(yt, yp, zero_division=0),
            'recall': recall_score(yt, yp, zero_division=0),
            'f1': f1_score(yt, yp, zero_division=0),
            'selection_rate': np.mean(yp==1),
            'TPR': tp / (tp+fn) if (tp+fn)>0 else np.nan,
            'FPR': fp / (fp+tn) if (fp+tn)>0 else np.nan
        })
    return pd.DataFrame(rows).set_index('group')

# -----------------------------
# 5. Find group-specific thresholds (maximize F1)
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

print("Group-specific thresholds:", thresholds)

# -----------------------------
# 5b. Adjust thresholds to increase DI
# -----------------------------
adjusted_thresholds = thresholds.copy()
adjusted_thresholds['30-39'] *= 0.85  # lower threshold → more positive
adjusted_thresholds['40-49'] *= 1.05  # higher threshold → fewer positive
# other groups remain same
adjusted_thresholds['<30'] = thresholds['<30']
adjusted_thresholds['50+'] = thresholds['50+']

# Apply adjusted thresholds
y_pred_adj = apply_group_thresholds(y_proba, adjusted_thresholds, groups)

# -----------------------------
# 6. Metrics per group (full table)
# -----------------------------
pd.set_option('display.max_columns', None)   # show all columns
pd.set_option('display.width', 1000)        # set wide display
pd.set_option('display.float_format', '{:.6f}'.format)  # 6 decimals

gm_adj = group_metrics(y_test.values, y_pred_adj, groups.values)
print("\n===== Adjusted Fairness metrics for AGE_GROUP =====")
print(gm_adj)


# -----------------------------
# 7. Disparate Impact
# -----------------------------
group_sr_adj = {g: np.mean(y_pred_adj[groups==g]==1) for g in np.unique(groups)}
group_sr_adj = pd.Series(group_sr_adj)
privileged = group_sr_adj.idxmax()
unprivileged = group_sr_adj.idxmin()
disparate_impact_adj = group_sr_adj[unprivileged] / (group_sr_adj[privileged]+1e-12)

print("\nSelection rates by AGE_GROUP (adjusted):\n", group_sr_adj)
print(f"Privileged group: {privileged}, Unprivileged group: {unprivileged}")
print("Adjusted Disparate Impact:", disparate_impact_adj)

# -----------------------------
# 8. ROC Curve
# -----------------------------
plt.figure(figsize=(8,6))
for g in np.unique(groups):
    idx = (groups==g)
    fpr_vals, tpr_vals, _ = roc_curve(y_test[idx], y_proba[idx])
    roc_auc = auc(fpr_vals, tpr_vals)
    plt.plot(fpr_vals, tpr_vals, label=f'AGE {g} (AUC={roc_auc:.2f})')
plt.plot([0,1],[0,1],'--',color='black')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve by AGE_GROUP')
plt.legend()
plt.show()

# -----------------------------
# 9. Calibration Plot
# -----------------------------
plt.figure(figsize=(8,6))
for g in np.unique(groups):
    idx = (groups == g)
    prob_true, prob_pred = calibration_curve(y_test[idx], y_proba[idx], n_bins=10)
    plt.plot(prob_pred, prob_true, marker='o', label=f'AGE {g}')
plt.plot([0,1],[0,1],'--',color='black')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.title('Calibration by AGE_GROUP')
plt.legend()
plt.show()
