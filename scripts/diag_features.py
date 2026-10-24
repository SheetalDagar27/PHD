#!/usr/bin/env python3
# Step 7. Single-feature check: mean per-virus AUC of every haplotype feature against the strict label.
# Input : 06_features/labeled_features_v2.csv
# Output: table printed on screen
import csv, os, numpy as np
from sklearn.metrics import roc_auc_score
R = os.path.expanduser("~/PHD")
rows = [r for r in csv.DictReader(open(f"{R}/06_features/labeled_features_v2.csv")) if r["is_root"] == "0" and r["acc_label_strict"] in ("0", "1")]
feats = ["n_seqs","n_mut","n_snp","n_indel","n_new_vs_parent","n_lost_vs_parent","parent_dist","nn_dist","mean_child_dist","max_child_dist","depth","depth_rel","path_len_from_root","n_children","is_leaf","subtree_haps","subtree_seqs","ts_fraction","mean_pos_rel","sd_pos_rel","mut_density","n_countries","top_country_share","freq_in_virus"]
vir = sorted({r["virus"] for r in rows}); res = []
for f in feats:
    a = []
    for v in vir:
        s = [r for r in rows if r["virus"] == v]; y = np.array([int(r["acc_label_strict"]) for r in s])
        if min((y == 0).sum(), (y == 1).sum()) < 5: continue
        x = np.array([float(r[f]) for r in s])
        if x.std() > 0: a.append(roc_auc_score(y, x))
    a = np.array(a); res.append((abs(a.mean() - .5), f, a.mean(), int((a > .5).sum()), int((a < .5).sum())))
print(f"{'feature':22s} mean_AUC  viruses(AUC>0.5 / <0.5)")
for _, f, m, up, dn in sorted(res, reverse=True): print(f"{f:22s} {m:.3f}    {up} / {dn}")
