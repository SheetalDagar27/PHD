#!/usr/bin/env python3
# Step 9. Same test as run_ml_lovo.py, with features ranked within each virus.
# Input : 06_features/labeled_features_v2.csv
# Output: 07_ml_results/lovo_rank_strict.csv
import csv, os, warnings, numpy as np
warnings.filterwarnings("ignore")
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
R = os.path.expanduser("~/PHD"); LABEL = "acc_label_strict"
rows = [r for r in csv.DictReader(open(f"{R}/06_features/labeled_features_v2.csv")) if r["is_root"] == "0" and r[LABEL] in ("0", "1")]
RANKED = ["n_mut","n_new_vs_parent","n_lost_vs_parent","parent_dist","nn_dist","mean_child_dist","max_child_dist","depth","path_len_from_root","n_children","subtree_haps","ts_fraction","mean_pos_rel","sd_pos_rel"]
y = np.array([int(r[LABEL]) for r in rows]); vir = np.array([r["virus"] for r in rows])
X = np.zeros((len(rows), len(RANKED) + 1))
for v in set(vir):
    idx = np.where(vir == v)[0]
    for j, c in enumerate(RANKED):
        x = np.array([float(rows[i][c]) for i in idx]); X[idx, j] = (rankdata(x) - 0.5) / len(x)
X[:, -1] = [float(r["is_leaf"]) for r in rows]
MODELS = {"LogReg": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
 "SVM": lambda: SVC(kernel="rbf", class_weight="balanced"),
 "DTree": lambda: DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
 "RF": lambda: RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=42),
 "GBM": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)}
print(f"within-virus rank features | n={len(y)} viruses={len(set(vir))} majority-acc={max((y==0).mean(),(y==1).mean()):.3f}")
out = []
for mn, mf in MODELS.items():
    T, P, S, aucs = [], [], [], []
    for tv in dict.fromkeys(vir):
        te = vir == tv; tr = ~te
        m = mf().fit(X[tr], y[tr]); pr = m.predict(X[te])
        s = m.predict_proba(X[te])[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X[te])
        T += list(y[te]); P += list(pr); S += list(s)
        if len(set(y[te])) == 2: aucs.append(roc_auc_score(y[te], s))
    T, P, S = map(np.array, (T, P, S)); a = np.array(aucs)
    rec = dict(model=mn, acc=accuracy_score(T, P), f1=f1_score(T, P), mcc=matthews_corrcoef(T, P), precision=precision_score(T, P, zero_division=0),
               recall=recall_score(T, P), auc_pooled=roc_auc_score(T, S), auc_per_virus_mean=a.mean(), viruses_auc_gt_0_5=f"{int((a>.5).sum())}/{len(a)}")
    out.append(rec); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
with open(f"{R}/07_ml_results/lovo_rank_strict.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved")
