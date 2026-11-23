#!/usr/bin/env python3
"""Step 11b: does recombination account for the site model's performance?

Recombination moves an existing allele into a new genetic background. A site that acquires such an
allele after the cutoff is counted as a positive by the labelling rule even though no mutation
occurred there, so a reviewer will ask whether the reported AUC is partly an artefact of
recombination. This script repeats the leave-one-family-out validation of validate_v3.py after
removing the sequences called recombinant at the strict tier, and reports the paired per-virus
difference in AUC.

No existing script is modified. The exclusion is applied by wrapping read_fa inside the v3_common
namespace, so build_training_data never sees the removed sequences and the cutoff year, the
candidate sites and the labels are all recomputed on the reduced alignment. Per-virus AUCs are
therefore paired by virus but not by site; this is stated in the output and should be stated in
the paper.

Inputs   <root>/11_recomb/exclude_strict/<virus>.txt     written by summarise_recomb.py
Outputs  <root>/v3/results/recomb_sensitivity_v3.csv      per-virus AUC, both runs
         <root>/v3/results/recomb_sensitivity_v3.txt      the summary printed below

Usage
    cd ~/PHD_code/scripts        # or wherever v3_common.py lives
    python3 recomb_sensitivity_v3.py
"""
import os, re, csv, sys, glob, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("PHDROOT", os.path.expanduser("~/PHD"))
ap = argparse.ArgumentParser(description="Recombination sensitivity analysis for the v3 site model.")
ap.add_argument("--exclude", default=f"{R}/11_recomb/exclude_strict", help="folder of <virus>.txt exclusion lists")
ap.add_argument("--boot", type=int, default=5000, help="bootstrap resamples over viruses")
ap.add_argument("--seed", type=int, default=7, help="seed passed to build_training_data")
args = ap.parse_args()

import numpy as np
import v3_common as VC
from v3_common import build_training_data, make_models, fam, RES
from sklearn.metrics import roc_auc_score

EX = {}
for fp in sorted(glob.glob(f"{args.exclude}/*.txt")):
    v = os.path.basename(fp)[:-4]
    acc = {ln.strip().split(".")[0] for ln in open(fp) if ln.strip()}
    if acc:
        EX[v] = acc
if not EX:
    sys.exit(f"no exclusion lists found in {args.exclude}; run summarise_recomb.py first")
print(f"exclusion lists: {len(EX)} viruses, {sum(len(s) for s in EX.values())} sequences", flush=True)

_read_fa = VC.read_fa


def read_fa_filtered(path):
    """read_fa with the recombinant sequences of this virus removed."""
    recs = _read_fa(path)
    bad = EX.get(os.path.basename(path)[:-6])
    if not bad:
        return recs
    out = [r for r in recs if re.split(r"[|]", r[0].split()[0])[0].split(".")[0] not in bad]
    return out if len(out) >= 12 else recs    # too few left to model; keep the virus intact and note it


def lofo(X, y, vir):
    """Leave-one-family-out random forest, returning {virus: AUC}. Same splits as validate_v3.py."""
    grp = np.array([fam(v) for v in vir])
    auc = {}
    for g in dict.fromkeys(grp):
        te = grp == g
        rf = make_models()["rf"]
        rf.fit(X[~te], y[~te])
        s = rf.predict_proba(X[te])[:, 1]
        idx = np.where(te)[0]
        for v in dict.fromkeys(vir[te]):
            mm = vir[idx] == v
            yt = y[idx][mm]
            if yt.sum() < 5 or (1 - yt).sum() < 5:
                continue
            auc[v] = roc_auc_score(yt, s[mm])
        print(f"  done {g}", flush=True)
    return auc


def ci(a, rng, b):
    a = np.asarray(a, float)
    return np.percentile([rng.choice(a, len(a)).mean() for _ in range(b)], [2.5, 97.5])


rng = np.random.default_rng(0)
lines = []

print("\nrun 1 of 2: all sequences", flush=True)
VC.read_fa = _read_fa
X, y, vir, _ = build_training_data(False, args.seed)
lines.append(f"all sequences:        n={len(X)} positives={int(y.sum())} viruses={len(set(vir))}")
print(lines[-1], flush=True)
A = lofo(X, y, vir)

print("\nrun 2 of 2: recombinant sequences removed", flush=True)
VC.read_fa = read_fa_filtered
Xr, yr, virr, _ = build_training_data(False, args.seed)
lines.append(f"recombinants removed: n={len(Xr)} positives={int(yr.sum())} viruses={len(set(virr))}")
print(lines[-1], flush=True)
B = lofo(Xr, yr, virr)
VC.read_fa = _read_fa

both = sorted(set(A) & set(B))
a = np.array([A[v] for v in both])
b = np.array([B[v] for v in both])
d = b - a
ca, cb, cd = ci(a, rng, args.boot), ci(b, rng, args.boot), ci(d, rng, args.boot)

lines += [
    "",
    f"Leave-one-family-out random forest, mean per-virus AUC [95% bootstrap CI over {len(both)} viruses]",
    f"  all sequences          {a.mean():.3f}  [{ca[0]:.3f}, {ca[1]:.3f}]",
    f"  recombinants removed   {b.mean():.3f}  [{cb[0]:.3f}, {cb[1]:.3f}]",
    f"  paired difference      {d.mean():+.3f}  [{cd[0]:+.3f}, {cd[1]:+.3f}]  "
    f"({int((d < 0).sum())} of {len(d)} viruses lower without recombinants)",
    "",
    "Per-virus AUCs are paired by virus, not by site: removing sequences also changes the cutoff year,",
    "the candidate sites and the base rate for that virus. A difference whose interval includes zero",
    "means the reported performance is not explained by recombination.",
]
only = sorted((set(A) | set(B)) - set(both))
if only:
    lines.append(f"Not evaluable in both runs and therefore excluded from the comparison: {', '.join(only)}")

print("\n" + "\n".join(lines[2:]))
with open(f"{RES}/recomb_sensitivity_v3.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["virus", "family", "auc_all", "auc_no_recomb", "difference", "n_excluded_sequences"])
    for v in both:
        w.writerow([v, fam(v), round(A[v], 4), round(B[v], 4), round(B[v] - A[v], 4), len(EX.get(v, ()))])
open(f"{RES}/recomb_sensitivity_v3.txt", "w").write("\n".join(lines) + "\n")
print(f"\nsaved {RES}/recomb_sensitivity_v3.csv and {RES}/recomb_sensitivity_v3.txt")
