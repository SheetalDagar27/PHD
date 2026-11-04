#!/usr/bin/env python3
# Baselines and subset analyses for the version-3 site model. Reuses build_training_data, fam and make_models
#   from v3_common, so the features, candidate sites, labels and leave-one-family-out split are identical to the
#   reference validation. For each method it reports the mean per-virus AUC with a 95% bootstrap interval over
#   viruses (5000 resamples; viruses with at least 5 positives and 5 negatives):
#     random (seeded); single features cp3, syn_frac, dens30, log_dist_poly scored without training using the sign
#     that is better on the training families; LogReg on the 8 codon features; and the full 24-feature RF (reference).
#   It also reports the RF on all viruses, excluding Potyviridae, Potyviridae only, and the mean of per-family means,
#   plus a pooled precision-recall curve (AP and base rate) and a 10-bin calibration table for the RF flag.
# Output under v3/results/: site_baselines_v3.csv, site_baselines_v3_summary.txt, site_baselines_v3_pr_curve.png,
#   site_baselines_v3_calibration.png. Run from the scripts folder so the sibling imports resolve.
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from v3_common import *

SINGLE = ["cp3", "syn_frac", "dens30", "log_dist_poly"]   # single-feature baselines
CODON = list(SL.FANN)                                     # coding, cp1, cp2, cp3, syn_frac, ts_syn, tv_syn, stop_frac
METHODS = ["random"] + SINGLE + ["lr_codon", "rf_all24"]
si = {f: ALLF.index(f) for f in SINGLE}
ci_codon = [ALLF.index(f) for f in CODON]

X, y, vir, yns = build_training_data(False, 7)
print(f"data: n={len(X)} positives={int(y.sum())} viruses={len(set(vir))}", flush=True)
grp = np.array([fam(v) for v in vir])
rscore = np.random.default_rng(12345).random(len(X))      # seeded random scores

rows = []
pool_s, pool_y = [], []                                   # out-of-fold RF scores/labels, pooled over evaluated viruses
for g in dict.fromkeys(grp):
    te = grp == g; tr = ~te
    rf = make_models()["rf"]; rf.fit(X[tr], y[tr])
    lrc = make_models()["lr"]; lrc.fit(X[tr][:, ci_codon], y[tr])
    rf_te = rf.predict_proba(X[te])[:, 1]
    lr_te = lrc.predict_proba(X[te][:, ci_codon])[:, 1]
    sign = {f: (1.0 if roc_auc_score(y[tr], X[tr, fi]) >= 0.5 else -1.0) for f, fi in si.items()}  # sign from training families
    for v in dict.fromkeys(vir[te]):
        mm = vir[te] == v; yt = y[te][mm]
        if yt.sum() < 5 or (yt == 0).sum() < 5: continue
        scores = {"random": rscore[te][mm], "lr_codon": lr_te[mm], "rf_all24": rf_te[mm]}
        for f, fi in si.items():
            scores[f] = sign[f] * X[te][mm, fi]
        for m, s in scores.items():
            rows.append(dict(method=m, family=g, virus=v, auc=roc_auc_score(yt, s),
                             n_pos=int(yt.sum()), n_neg=int((yt == 0).sum())))
        pool_s.append(rf_te[mm]); pool_y.append(yt)
    print("done", g, flush=True)

with open(f"{RES}/site_baselines_v3.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "family", "virus", "auc", "n_pos", "n_neg"])
    w.writeheader(); w.writerows(rows)

# --- bootstrap over viruses ---
boot = np.random.default_rng(0)
def ci95(a):
    a = np.asarray(a, float)
    bs = [boot.choice(a, len(a)).mean() for _ in range(5000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return a.mean(), lo, hi, len(a)

by_method = {m: np.array([r["auc"] for r in rows if r["method"] == m]) for m in METHODS}

# --- RF subset analyses ---
rf_rows = [r for r in rows if r["method"] == "rf_all24"]
rf_all = np.array([r["auc"] for r in rf_rows])
rf_nonpoty = np.array([r["auc"] for r in rf_rows if r["family"] != "Potyviridae"])
rf_poty = np.array([r["auc"] for r in rf_rows if r["family"] == "Potyviridae"])
fam_means = {}
for r in rf_rows: fam_means.setdefault(r["family"], []).append(r["auc"])
mean_of_fam = float(np.mean([np.mean(v) for v in fam_means.values()]))

# --- pooled PR curve and calibration for the RF flag ---
ps = np.concatenate(pool_s); py = np.concatenate(pool_y)
prec, rec, _ = precision_recall_curve(py, ps)
ap = average_precision_score(py, ps); base = float(py.mean())
bins = np.linspace(0, 1, 11); binid = np.clip(np.digitize(ps, bins) - 1, 0, 9)
cal = []
for b in range(10):
    msk = binid == b; n = int(msk.sum())
    cal.append((bins[b], bins[b + 1], n,
                float(ps[msk].mean()) if n else float("nan"),
                float(py[msk].mean()) if n else float("nan")))

# --- figures ---
plt.figure(figsize=(6, 5))
plt.plot(rec, prec, lw=2, color="#1f77b4", label=f"RF (AP={ap:.3f})")
plt.hlines(base, 0, 1, colors="grey", linestyles="--", label=f"base rate = {base:.3f}")
plt.xlabel("Recall", fontsize=12); plt.ylabel("Precision", fontsize=12)
plt.title("RF site risk: precision-recall (pooled over viruses)", fontsize=12)
plt.ylim(0, min(1.0, max(prec) * 1.1 + 0.02)); plt.legend(fontsize=11)
plt.tight_layout(); plt.savefig(f"{RES}/site_baselines_v3_pr_curve.png", dpi=150); plt.close()

d = [(p, o) for _, _, n, p, o in cal if n > 0]
pm = [p for p, o in d]; obs = [o for p, o in d]; mx = max(pm + obs) if d else 1.0
plt.figure(figsize=(6, 5))
plt.plot([0, mx], [0, mx], "--", color="grey", label="perfect calibration")
plt.plot(pm, obs, "o-", color="#d62728", label="RF")
plt.xlabel("Mean predicted probability", fontsize=12); plt.ylabel("Observed positive rate", fontsize=12)
plt.title("RF site risk: calibration (pooled, 10 bins)", fontsize=12)
plt.legend(fontsize=11); plt.tight_layout()
plt.savefig(f"{RES}/site_baselines_v3_calibration.png", dpi=150); plt.close()

# --- summary ---
L = []
L.append("Site-level baselines and subset analyses (version 3)")
L.append(f"data: n={len(X)} sites, positives={int(y.sum())}, viruses={len(set(vir))}; "
         f"evaluated viruses (>=5 pos & >=5 neg) = {len(rf_all)}")
L.append("")
L.append("Leave-one-family-out, mean per-virus AUC [95% bootstrap CI over viruses, 5000 resamples]")
L.append(f"  {'method':14s}  {'AUC':>6s}  {'95% CI':>16s}  {'n_vir':>5s}")
for m in METHODS:
    mean, lo, hi, n = ci95(by_method[m])
    L.append(f"  {m:14s}  {mean:6.3f}  [{lo:.3f}, {hi:.3f}]  {n:5d}")
L.append("")
L.append("Random forest (all 24 features) by subset")
for name, a in [("all viruses", rf_all), ("excluding Potyviridae", rf_nonpoty), ("Potyviridae only", rf_poty)]:
    mean, lo, hi, n = ci95(a)
    L.append(f"  {name:22s}  AUC {mean:6.3f}  [{lo:.3f}, {hi:.3f}]  n_vir={n}")
L.append(f"  {'mean of per-family means':22s}  AUC {mean_of_fam:6.3f}  (over {len(fam_means)} families)")
L.append("")
L.append(f"RF flag, pooled over {len(rf_all)} viruses: average precision = {ap:.3f}, base rate = {base:.3f}, "
         f"enrichment AP/base = {ap / base:.2f}x")
L.append("")
L.append("Calibration (10 equal-width bins of predicted probability)")
L.append(f"  {'bin':>12s}  {'n':>8s}  {'mean_pred':>10s}  {'obs_rate':>9s}")
for a, bb, n, p, o in cal:
    L.append(f"  [{a:.1f},{bb:.1f})  {n:8d}  {p:10.4f}  {o:9.4f}")
summary = "\n".join(L)
with open(f"{RES}/site_baselines_v3_summary.txt", "w") as f:
    f.write(summary + "\n")
print("\n" + summary, flush=True)
print("\nsaved:", f"{RES}/site_baselines_v3.csv", f"{RES}/site_baselines_v3_summary.txt",
      f"{RES}/site_baselines_v3_pr_curve.png", f"{RES}/site_baselines_v3_calibration.png", flush=True)
