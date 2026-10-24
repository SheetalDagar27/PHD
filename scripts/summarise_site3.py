#!/usr/bin/env python3
# Summary of site3_perfvirus.csv: mean per-virus AUC with bootstrap interval, real versus shuffled dates, effect
#   of the amino-acid features.
# Usage : python3 summarise_site3.py 07_ml_results/site3_perfvirus.csv
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1], keep_default_na=False, na_values=["","nan","NaN"]); rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3: return (np.nan, np.nan)
    b = [rng.choice(x, len(x)).mean() for _ in range(5000)]; return np.percentile(b, 2.5), np.percentile(b, 97.5)
print("=== mean per-virus AUC (all-site AUC | non-synonymous AUC) ===")
for sch in ("LOVO", "LOFO"):
    r = d[(d.scheme == sch) & (d["data"] == "real")]
    if r.empty: continue
    print(f"[{sch}, real dates]")
    for (st, mo), g in r.groupby(["set", "model"]):
        lo, hi = ci(g.auc); print(f"  {st:16s}{mo:7s} AUC {g.auc.mean():.3f} [{lo:.3f},{hi:.3f}] n={len(g)}   nonsyn {g.auc_nonsyn.mean():.3f} (n={g.auc_nonsyn.notna().sum()})")
real = d[(d.scheme == "LOFO") & (d["data"] == "real")]; null = d[(d.scheme == "LOFO") & (d["data"] == "null")]
if not null.empty:
    print(f"\n=== LOFO real vs shuffled-date control (mean over {null.seed.nunique()} seeds, paired per virus) ===")
    nm = null.groupby(["set", "model", "virus"]).agg(auc=("auc", "mean"), nonsyn=("auc_nonsyn", "mean")).reset_index()
    for (st, mo), g in real.groupby(["set", "model"]):
        m = g.merge(nm[(nm.set == st) & (nm.model == mo)], on="virus", suffixes=("", "_n"))
        df = m.auc - m.auc_n; lo, hi = ci(df); dn = (m.auc_nonsyn - m.nonsyn).dropna(); lo2, hi2 = ci(dn)
        print(f"  {st:16s}{mo:7s} real {m.auc.mean():.3f} null {m.auc_n.mean():.3f} diff {df.mean():+.3f} [{lo:+.3f},{hi:+.3f}] (n={len(m)})   nonsyn diff {dn.mean():+.3f} [{lo2:+.3f},{hi2:+.3f}]")
print("\n=== effect of adding amino-acid features (all_aa minus all), LOFO real, paired per virus ===")
for mo in ("LogReg", "RF"):
    a = real[(real.set == "all") & (real.model == mo)].set_index("virus"); b = real[(real.set == "all_aa") & (real.model == mo)].set_index("virus")
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner"); df = j.auc_b - j.auc_a; lo, hi = ci(df); dn = (j.auc_nonsyn_b - j.auc_nonsyn_a).dropna(); lo2, hi2 = ci(dn)
    print(f"  {mo:7s} all-site {df.mean():+.4f} [{lo:+.4f},{hi:+.4f}]   non-synonymous {dn.mean():+.4f} [{lo2:+.4f},{hi2:+.4f}] (n={len(dn)})")
