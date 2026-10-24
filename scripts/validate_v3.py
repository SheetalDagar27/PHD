#!/usr/bin/env python3
# Leave-one-family-out test of the version 3 site model (LogReg, RF and their average). Also reports precision,
#   recall and enrichment of the high-risk flag (top 10% of sites of a virus).
# Output: v3/results/validation_lofo_v3.csv
import csv, time
from v3_common import *
X, y, vir, yns = build_training_data(False, 7)
print(f"data: n={len(X)} positives={int(y.sum())} viruses={len(set(vir))}", flush=True)
grp = np.array([fam(v) for v in vir]); rows = []
for g in dict.fromkeys(grp):
    te = grp == g; tr = ~te; ms = make_models()
    for m in ms.values(): m.fit(X[tr], y[tr])
    P = {"lr": ms["lr"].predict_proba(X[te])[:, 1], "rf": ms["rf"].predict_proba(X[te])[:, 1]}; P["avg"] = 0.5 * (P["lr"] + P["rf"])
    idx = np.where(te)[0]
    for v in dict.fromkeys(vir[te]):
        mm = vir[idx] == v; yt = y[idx][mm]
        if yt.sum() < 5 or (1 - yt).sum() < 5: continue
        for k, s in P.items():
            s = s[mm]; thr = np.quantile(s, 0.90); flag = s >= thr; tp = int((flag & (yt == 1)).sum())
            rows.append(dict(family=g, virus=v, model=k, auc=roc_auc_score(yt, s), precision_top10=tp / flag.sum(), recall_top10=tp / yt.sum(),
                             lift_top10=(tp / flag.sum()) / yt.mean(), base_rate=yt.mean(), n_pos=int(yt.sum())))
    print("done", g, flush=True)
with open(f"{RES}/validation_lofo_v3.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
rng = np.random.default_rng(0)
print("\nLeave-one-family-out, mean per-virus (95% CI over viruses)")
for k in ("lr", "rf", "avg"):
    r = [x for x in rows if x["model"] == k]; a = np.array([x["auc"] for x in r])
    ci = np.percentile([rng.choice(a, len(a)).mean() for _ in range(5000)], [2.5, 97.5])
    print(f"  {k:4s} AUC {a.mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}] n={len(a)}  top-10% flag: precision {np.mean([x['precision_top10'] for x in r]):.3f} (base rate {np.mean([x['base_rate'] for x in r]):.3f}), recall {np.mean([x['recall_top10'] for x in r]):.3f}, enrichment {np.mean([x['lift_top10'] for x in r]):.2f}x")
print("saved", f"{RES}/validation_lofo_v3.csv")
