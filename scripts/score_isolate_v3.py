#!/usr/bin/env python3
# Version 3 scorer for a new isolate.
# Usage : python3 score_isolate_v3.py "<virus name>" new.fasta [--aligned combined.fasta] [--panel panel.fasta]
# Output: v3/10_scorer_v3/ (report, site risk table, differences table, risk map)
import sys, subprocess
from score_lib_v3 import *
if len(sys.argv) < 3: sys.exit('usage: python3 score_isolate_v3.py "<virus name>" new.fasta [--aligned combined.fasta] [--panel panel.fasta]')
name, newfa = sys.argv[1], sys.argv[2]
arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
aligned, panel = arg("--aligned"), arg("--panel")
slug = re.sub(r"[^A-Za-z0-9]+", "_", name); tag = slug + "__" + re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(newfa).rsplit(".", 1)[0]) + "_v3"
ref_aln = panel or f"{ALN}/{name}.fasta"
if aligned is None:
    comb = f"{OUT}/{tag}_aligned.fasta"
    with open(comb, "w") as fh: subprocess.run(["mafft", "--quiet", "--thread", "4", "--keeplength", "--add", newfa, ref_aln], stdout=fh, check=True)
else: comb = aligned
recs = read_fa(comb); old_names = {r[0] for r in read_fa(ref_aln)}
old = [r for r in recs if r[0] in old_names]; new = [r for r in recs if r[0] not in old_names]
if not new: sys.exit("no new sequences found in the alignment")
mdl = joblib.load(f"{OUT}/site_model_v3.joblib")
P = panel_features(old)
if P is None: sys.exit("too few conserved columns to rank features")
if not P["ann"]: print("WARNING: no annotated reference; coding features set to zero")
p, pct = site_risk(P, mdl); A, B, n, L, idx, apre, mono, covp, G, info, cp = P["A"], conv(new), P["n"], P["L"], P["idx"], P["apre"], P["mono"], P["covp"], P["G"], P["info"], P["cp"]
LET = np.array(list("ACGTN"))
with open(f"{OUT}/{tag}_site_risk.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["aln_col", "consensus", "status", "coverage", "coding", "codon_pos", "syn_frac", "risk_score", "risk_percentile", "high_risk_flag"])
    for c in range(L):
        w.writerow([c + 1, LET[apre[c]], "conserved" if mono[c] else "variable", round(covp[c], 3), int(G[c, 0]), int(np.argmax(G[c, 1:4]) + 1) if G[c, 0] else 0,
                    round(G[c, 4], 3), round(p[c], 4), "" if np.isnan(pct[c]) else round(pct[c], 4), "" if np.isnan(pct[c]) else ("yes" if pct[c] >= 0.9 else "no")])
valid_old = A < 4; rs = np.random.default_rng(1); samp = rs.choice(n, min(150, n), replace=False); ref_nn = []
for s in samp:
    ok = valid_old & valid_old[s][None, :]; mm = ((A != A[s][None, :]) & ok).sum(1) / np.maximum(1, ok.sum(1)); mm[s] = np.inf; ref_nn.append(mm.min())
ref_nn = np.array(ref_nn); rows_iso = []
lines = [f"Isolate report (v3): {name}", f"Panel: {n} sequences, alignment length {L}, annotated reference: {P['ann'][0] if P['ann'] else 'none'}", ""]
for k, r in enumerate(new):
    m = isolate_metrics(P, B[k], pct); diff, novel, nonsyn, valid = m["diff"], m["novel"], m["nonsyn"], m["valid"]
    for c in np.where(diff)[0]:
        rows_iso.append([r[0][:60], c + 1, LET[apre[c]], LET[B[k][c]], m["cls"][c], int(novel[c]), "conserved" if mono[c] else "variable", round(pct[c], 3), "yes" if pct[c] >= 0.9 else "no"])
    hi = diff & (pct >= 0.9)
    lines += [f"Sequence: {r[0][:70]}", f"  columns compared: {int(valid.sum())}; differences from panel consensus: {int(diff.sum())} ({100 * diff.sum() / max(1, valid.sum()):.2f}%)",
              f"  alleles never seen in the panel: {int(novel.sum())}; non-synonymous differences: {int(nonsyn[diff].sum())}; novel non-synonymous: {int((novel & nonsyn).sum())}",
              f"  differences at high-risk sites (flag = yes, top 10% of predicted variation-risk): {int(hi.sum())}; mean risk percentile of its differences: {np.nanmean(pct[diff]) if diff.any() else float('nan'):.2f} (0.50 = average site)",
              f"  nearest panel sequence differs at {100 * m['nn']:.2f}% of sites; this is farther than {100 * float((ref_nn < m['nn']).mean()):.0f}% of panel sequences are from their own nearest neighbour", ""]
with open(f"{OUT}/{tag}_isolate_differences.tsv", "w") as fh:
    fh.write("sequence\taln_col\tconsensus\tallele\tclass\tnovel_allele\tsite_status\trisk_percentile\thigh_risk_flag\n")
    for r in rows_iso: fh.write("\t".join(map(str, r)) + "\n")
cd = mdl.get("card", {}).get("results", {}).get(mdl.get("card", {}).get("chosen", ""), {})
val = f" Leave-one-family-out validation (mean per-virus AUC {cd['auc']:.2f}; top-10% flag precision {cd['precision']:.3f}, enrichment {cd['lift']:.1f}x)." if cd else ""
lines += [f"Notes (model v3, amino-acid features): risk percentile ranks alignment columns of this virus by a model trained on {len(mdl['viruses'])} plant RNA viruses to predict which conserved positions later gain new alleles.{val}",
          "It describes variation potential and novelty. It is NOT a validated predictor of whether an isolate will become epidemic (time-specific emergence was not predictable against shuffled-date controls)."]
open(f"{OUT}/{tag}_isolate_report.txt", "w").write("\n".join(lines)); print("\n".join(lines))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 3.2)); ax.plot(idx + 1, np.nan_to_num(pct, nan=0), color="#9aa5b1", lw=0.6); ax.axhline(0.9, color="#888", lw=0.6, ls="--")
    for r in rows_iso: ax.scatter(r[1], r[7], s=28 if r[5] else 10, color="#c0392b" if r[4] in ("nonsyn", "stop") else "#2e86c1", zorder=3)
    ax.set_xlabel("alignment column"); ax.set_ylabel("risk percentile"); ax.set_title(f"{name} (v3): per-site variation risk; dashed = high-risk flag (red = non-synonymous difference, blue = other)")
    fig.tight_layout(); fig.savefig(f"{OUT}/{tag}_risk_map.png", dpi=140)
except Exception as e: print("plot skipped:", e)
print("outputs in", OUT, "prefix", tag)
