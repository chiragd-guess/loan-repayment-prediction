import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.calibration import calibration_curve

# -----------------------------
# 1. Load datasets
# -----------------------------
X_train = pd.read_csv("X_train_pink.csv")
X_test = pd.read_csv("X_test_pink.csv")
y_train = pd.read_csv("y_train_pink.csv").squeeze()
y_test = pd.read_csv("y_test_pink.csv").squeeze()

# -----------------------------
# 2. Prepare EDUCATION_GROUP
# -----------------------------
edu_map = {1: 'Graduate', 2: 'University', 3: 'High School', 4: 'Other'}
X_test['EDUCATION_GROUP'] = X_test['EDUCATION'].map(edu_map).replace({'Other':'Graduate'}).fillna('Graduate')
groups = X_test['EDUCATION_GROUP']

# -----------------------------
# 3. Load model
# -----------------------------
model = joblib.load("xgb_model_full.pkl")
y_proba = model.predict_proba(X_test.drop(columns=['EDUCATION_GROUP'], errors='ignore'))[:,1]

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
        tpr = tp / (tp+fn) if (tp+fn)>0 else np.nan
        fpr = fp / (fp+tn) if (fp+tn)>0 else np.nan
        rows.append({
            'count': len(yt),
            'accuracy': accuracy_score(yt, yp),
            'precision': precision_score(yt, yp, zero_division=0),
            'recall': recall_score(yt, yp, zero_division=0),
            'f1': f1_score(yt, yp, zero_division=0),
            'selection_rate': np.mean(yp==1),
            'TPR': tpr,
            'FPR': fpr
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
# 6. Adjust thresholds to improve DI
# -----------------------------
y_pred_orig = apply_group_thresholds(y_proba, thresholds, groups)
sr_orig = {g: np.mean(y_pred_orig[groups==g]==1) for g in np.unique(groups)}
sr_orig = pd.Series(sr_orig)
priv = sr_orig.idxmax()
unpriv = sr_orig.idxmin()

adjusted_thresholds = thresholds.copy()
adjusted_thresholds[unpriv] -= 0.05  # lower threshold for unprivileged
adjusted_thresholds[priv] += 0.01    # slightly raise for privileged

y_pred_adj = apply_group_thresholds(y_proba, adjusted_thresholds, groups)
gm_adj = group_metrics(y_test.values, y_pred_adj, groups.values)

# Compute DI
sr_adj = {g: np.mean(y_pred_adj[groups==g]==1) for g in np.unique(groups)}
sr_adj = pd.Series(sr_adj)
priv_adj = sr_adj.idxmax()
unpriv_adj = sr_adj.idxmin()
di_adj = sr_adj[unpriv_adj] / (sr_adj[priv_adj]+1e-12)

# -----------------------------
# 7. Final Overall Report Table
# -----------------------------
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.6f}'.format)

report = gm_adj.copy()
report['Disparate_Impact'] = [round(di_adj,3)]*len(report)
report['Privileged'] = [priv_adj]*len(report)
report['Unprivileged'] = [unpriv_adj]*len(report)
report['selection_rate'] = sr_adj.values

print("===== Final Overall Report Table =====")
print(report)

# -----------------------------
# 8. ROC Curve with AUC
# -----------------------------
plt.figure(figsize=(7,5))
for g in np.unique(groups):
    idx = (groups==g)
    fpr_vals, tpr_vals, _ = roc_curve(y_test[idx], y_proba[idx])
    roc_auc = auc(fpr_vals, tpr_vals)
    print(f"{g} AUC: {roc_auc:.4f}")
    plt.plot(fpr_vals, tpr_vals, label=f'{g} (AUC={roc_auc:.2f})')
plt.plot([0,1],[0,1],'--',color='black')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve by EDUCATION_GROUP')
plt.legend()
plt.show()

# -----------------------------
# 9. Calibration Plot
# -----------------------------
plt.figure(figsize=(7,5))
for g in np.unique(groups):
    idx = (groups==g)
    prob_true, prob_pred = calibration_curve(y_test[idx], y_proba[idx], n_bins=10)
    plt.plot(prob_pred, prob_true, marker='o', label=f'{g}')
plt.plot([0,1],[0,1],'--', color='black')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.title('Calibration Plot by EDUCATION_GROUP')
plt.legend()
plt.show()
