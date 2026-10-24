#!/usr/bin/env python3
# Step 8. Leave-one-virus-out test of five classifiers on the haplotype features.
# Usage : python3 run_ml_lovo.py [acc_label | acc_label_strict]
# Input : 06_features/labeled_features_v2.csv
# Output: 07_ml_results/lovo_<label>.csv
import csv, sys, os, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
LABEL = sys.argv[1] if len(sys.argv) > 1 else "acc_label"
ROOT = os.path.expanduser("~/PHD"); os.makedirs(f"{ROOT}/07_ml_results", exist_ok=True)
rows = [r for r in csv.DictReader(open(f"{ROOT}/06_features/labeled_features_v2.csv")) if r["is_root"] == "0" and r[LABEL] in ("0", "1")]
COUNT = ["n_seqs","n_mut","n_snp","n_indel","n_new_vs_parent","n_lost_vs_parent","parent_dist","nn_dist","mean_child_dist","max_child_dist","depth","path_len_from_root","n_children","subtree_haps","subtree_seqs","n_countries"]
RATIO = ["freq_in_virus","ts_fraction","mean_pos_rel","sd_pos_rel","mut_density","depth_rel","top_country_share","is_leaf"]
SIZE = {"n_seqs","freq_in_virus","subtree_seqs","n_countries","top_country_share"}
SETS = {"all": COUNT + RATIO, "no_size": [c for c in COUNT + RATIO if c not in SIZE]}
y = np.array([int(r[LABEL]) for r in rows]); vir = np.array([r["virus"] for r in rows])
def mk(cols): return np.array([[np.log1p(float(r[c])) if c in COUNT else float(r[c]) for c in cols] for r in rows])
MODELS = {
 "LogReg": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
 "SVM": lambda: SVC(kernel="rbf", class_weight="balanced"),
 "DTree": lambda: DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
 "RF": lambda: RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", n_jobs=-1, random_state=42),
 "GBM": lambda: GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42)}
print(f"label={LABEL}  n={len(y)}  viruses={len(set(vir))}  EST={int((y==0).sum())}  EMG={int((y==1).sum())}  majority-acc={max((y==0).mean(),(y==1).mean()):.3f}")
out = []
for fs, cols in SETS.items():
    X = mk(cols)
    for mn, mf in MODELS.items():
        T, P, S, aucs = [], [], [], []
        for tv in dict.fromkeys(vir):
            te = vir == tv; tr = ~te
            if len(set(y[tr])) < 2: continue
            sc = StandardScaler().fit(X[tr]); m = mf().fit(sc.transform(X[tr]), y[tr])
            Xt = sc.transform(X[te]); pr = m.predict(Xt)
            s = m.predict_proba(Xt)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(Xt)
            T += list(y[te]); P += list(pr); S += list(s)
            if len(set(y[te])) == 2: aucs.append(roc_auc_score(y[te], s))
        T, P, S = map(np.array, (T, P, S))
        rec = dict(features=fs, model=mn, acc=accuracy_score(T, P), f1=f1_score(T, P), mcc=matthews_corrcoef(T, P),
                   precision=precision_score(T, P, zero_division=0), recall=recall_score(T, P), auc_pooled=roc_auc_score(T, S),
                   auc_per_virus_mean=float(np.mean(aucs)) if aucs else float("nan"), n_virus_auc=len(aucs))
        out.append(rec); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
with open(f"{ROOT}/07_ml_results/lovo_{LABEL}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved", f"{ROOT}/07_ml_results/lovo_{LABEL}.csv")
