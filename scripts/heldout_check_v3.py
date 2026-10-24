#!/usr/bin/env python3
# Held-out isolate check of the version 3 scorer: isolates are removed from the panel, scored against the
#   remaining panel, and the sites where they differ are compared with conserved sites where they match the
#   consensus (0.5 = chance).
# Usage : python3 heldout_check_v3.py [--n 8]
# Output: v3/results/heldout_check_v3.csv
import csv, sys
from score_lib_v3 import *
N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 8
X, y, vir, yns = build_training_data(False, 7); grp = np.array([fam(v) for v in vir]); fam_models = {}
for g in dict.fromkeys(grp):
    tr = grp != g; m = make_models(); m["rf"].fit(X[tr], y[tr]); m["use"] = ["rf"]; fam_models[g] = m
    print("trained without", g, flush=True)
rows = []
for fn in sorted(f for f in os.listdir(SL.ALN) if f.endswith(".fasta")):
    v = fn[:-6]
    if v not in set(vir) or not os.path.exists(f"{SL.META}/{v}.tsv"): continue
    meta = {}
    for line in open(f"{SL.META}/{v}.tsv"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 4: meta[base(t[1])] = dfrac(t[2])
    recs = read_fa(f"{SL.ALN}/{fn}"); cand = []
    for i, r in enumerate(recs):
        d = meta.get(base(re.split(r"[|]", r[0].split()[0])[0]))
        s = r[1].upper(); cov = 1 - (s.count("-") + s.count("N")) / len(s)
        if d is not None and cov >= 0.8 and not r[0].startswith("NC_"): cand.append((d, i))
    cand.sort(reverse=True); mdl = fam_models[fam(v)]; got = 0
    for d, i in cand[:N]:
        old = recs[:i] + recs[i + 1:]; P = panel_features(old)
        if P is None: continue
        p, pct = site_risk(P, mdl); b = conv([recs[i]])[0]; m = isolate_metrics(P, b, pct)
        pos = m["novel"] & P["mono"]; neg = m["valid"] & P["mono"] & (b == P["apre"])
        if pos.sum() >= 3 and neg.sum() >= 10 and not np.isnan(pct[pos]).any():
            sel = pos | neg; auc = roc_auc_score(pos[sel].astype(int), pct[sel]); got += 1
            rows.append(dict(virus=v, isolate=recs[i][0][:40], date=round(d, 1), n_novel_conserved=int(pos.sum()), auc=auc, mean_pct_novel=float(np.mean(pct[pos])),
                             frac_novel_in_top10=float(np.mean(pct[pos] >= 0.9))))
    print(f"{v:50s} isolates scored={got}", flush=True)
with open(f"{RES}/heldout_check_v3.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import pandas as pd
d = pd.DataFrame(rows); pv = d.groupby("virus").agg(auc=("auc", "mean"), n=("auc", "size"), top10=("frac_novel_in_top10", "mean"))
rng = np.random.default_rng(0); a = pv.auc.values; ci = np.percentile([rng.choice(a, len(a)).mean() for _ in range(5000)], [2.5, 97.5])
print(f"\nHELD-OUT ISOLATES: {len(d)} isolates from {len(pv)} viruses")
print(f"mean per-virus AUC {a.mean():.3f} [95% CI {ci[0]:.3f}, {ci[1]:.3f}]; viruses with AUC>0.5: {int((a > .5).sum())}/{len(a)}")
print(f"share of novel alleles falling in the top-10% risk sites: {pv.top10.mean():.3f} (10% expected by chance)")
print("saved", f"{RES}/heldout_check_v3.csv")
