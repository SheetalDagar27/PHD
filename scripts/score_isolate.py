#!/usr/bin/env python3
# Version 1 scorer for a new isolate.
# Usage : python3 score_isolate.py "<virus name>" new.fasta [--aligned combined_alignment.fasta]
# Output: 10_scorer/<virus>__<file>_isolate_report.txt, _site_risk.csv, _isolate_differences.tsv, _risk_map.png
import sys, subprocess, joblib
from site_lib import *
if len(sys.argv) < 3: sys.exit('usage: python3 score_isolate.py "<virus name>" new.fasta [--aligned combined.fasta]')
name, newfa = sys.argv[1], sys.argv[2]
aligned = sys.argv[sys.argv.index("--aligned") + 1] if "--aligned" in sys.argv else None
OUT = f"{R}/10_scorer"; os.makedirs(OUT, exist_ok=True)
slug = re.sub(r"[^A-Za-z0-9]+", "_", name); tag = slug + "__" + re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(newfa).rsplit(".", 1)[0])
ref_aln = f"{ALN}/{name}.fasta"
if aligned is None:
    comb = f"{OUT}/{tag}_aligned.fasta"
    with open(comb, "w") as fh: subprocess.run(["mafft", "--quiet", "--thread", "4", "--keeplength", "--add", newfa, ref_aln], stdout=fh, check=True)
else: comb = aligned
recs = read_fa(comb); old_names = {r[0] for r in read_fa(ref_aln)}
old = [r for r in recs if r[0] in old_names]; new = [r for r in recs if r[0] not in old_names]
if not new: sys.exit("no new sequences found in the alignment")
conv = lambda rr: np.array([LUT[np.frombuffer(r[1].encode(), np.uint8)] for r in rr])
A, B = conv(old), conv(new); n, L = A.shape; idx = np.arange(L)
ann = get_annot(old); info = build_colinfo(ann[1], ann[2]) if ann else {}
if not ann: print("WARNING: no annotated reference; coding features set to zero")
cp = np.stack([(A == b).sum(0) for b in range(4)]); covp = cp.sum(0) / n
mono = ((cp > 0).sum(0) == 1) & (covp >= 0.5); apre = cp.argmax(0)
poly = ((cp >= 2).sum(0) >= 2).astype(float); pidx = np.where(poly > 0)[0]
cs = np.concatenate([[0], np.cumsum(poly)]); pos = np.searchsorted(pidx, idx)
dist = np.minimum(np.abs(idx - pidx[np.clip(pos - 1, 0, len(pidx) - 1)]), np.abs(pidx[np.clip(pos, 0, len(pidx) - 1)] - idx))
top = int(np.argmax([poly[idx % 3 == k].sum() for k in range(3)])); rel = (idx - top) % 3
gcs = np.concatenate([[0], np.cumsum((apre == 1) | (apre == 2))])
F = np.column_stack([wf(cs, 10, idx, L), wf(cs, 30, idx, L), wf(cs, 100, idx, L), np.log1p(dist), wf(gcs, 50, idx, L), idx / L, covp,
                     rel == 0, rel, apre == 0, apre == 1, apre == 2, apre == 3]).astype(float)
G = np.zeros((L, len(FANN)))
for c in range(L):
    inf = info.get(c)
    if inf is None: continue
    cols, ph, rev = inf; b = int(apre[c]); alts = [a for a in range(4) if a != b]; tsa = (b + 2) % 4
    cl = [alt_class(apre, cols, ph, rev, a) for a in alts]
    G[c, 0] = 1; G[c, 1 + ph] = 1; G[c, 4] = np.mean([x == "syn" for x in cl]); G[c, 7] = np.mean([x == "stop" for x in cl])
    G[c, 5] = float(alt_class(apre, cols, ph, rev, tsa) == "syn")
    G[c, 6] = np.mean([alt_class(apre, cols, ph, rev, a) == "syn" for a in alts if a != tsa])
X = np.hstack([F, G]); ref_idx = np.where(mono)[0]
if len(ref_idx) < 20: sys.exit("too few conserved columns to rank features")
for j in range(7): X[:, j] = np.searchsorted(np.sort(F[ref_idx, j]), F[:, j]) / len(ref_idx)
mdl = joblib.load(f"{OUT}/site_model.joblib")
p = 0.5 * (mdl["lr"].predict_proba(X)[:, 1] + mdl["rf"].predict_proba(X)[:, 1])
cov_ok = covp >= 0.5; pct = np.full(L, np.nan); pct[cov_ok] = rankdata(p[cov_ok]) / cov_ok.sum()
LET = np.array(list("ACGTN"))
with open(f"{OUT}/{tag}_site_risk.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["aln_col", "consensus", "status", "coverage", "coding", "codon_pos", "syn_frac", "risk_score", "risk_percentile"])
    for c in range(L):
        w.writerow([c + 1, LET[apre[c]], "conserved" if mono[c] else "variable", round(covp[c], 3), int(G[c, 0]), int(np.argmax(G[c, 1:4]) + 1) if G[c, 0] else 0,
                    round(G[c, 4], 3), round(p[c], 4), "" if np.isnan(pct[c]) else round(pct[c], 4)])
rows_iso = []; lines = [f"Isolate report: {name}", f"Panel: {n} sequences, alignment length {L}, annotated reference: {ann[0] if ann else 'none'}", ""]
valid_old = A < 4; rs = np.random.default_rng(1); samp = rs.choice(n, min(150, n), replace=False); ref_nn = []
for s in samp:
    ok = valid_old & valid_old[s][None, :]; mm = ((A != A[s][None, :]) & ok).sum(1) / np.maximum(1, ok.sum(1)); mm[s] = np.inf; ref_nn.append(mm.min())
ref_nn = np.array(ref_nn)
for k, r in enumerate(new):
    b = B[k]; ok = valid_old & (b < 4)[None, :]; mm = ((A != b[None, :]) & ok).sum(1) / np.maximum(1, ok.sum(1)); nn = float(mm.min())
    valid = (b < 4) & cov_ok; diff = valid & (b != apre); novel = diff & (cp[np.clip(b, 0, 3), idx] == 0)
    nonsyn = np.zeros(L, bool); cls = {}
    for c in np.where(diff)[0]:
        inf = info.get(c); cl = alt_class(apre, inf[0], inf[1], inf[2], int(b[c])) if inf else "noncoding"; cls[c] = cl; nonsyn[c] = cl in ("nonsyn", "stop")
        rows_iso.append([r[0][:60], c + 1, LET[apre[c]], LET[b[c]], cl, int(novel[c]), "conserved" if mono[c] else "variable", round(pct[c], 3)])
    hi = diff & (pct >= 0.9)
    lines += [f"Sequence: {r[0][:70]}", f"  columns compared: {int(valid.sum())}; differences from panel consensus: {int(diff.sum())} ({100 * diff.sum() / max(1, valid.sum()):.2f}%)",
              f"  alleles never seen in the panel: {int(novel.sum())}; non-synonymous differences: {int(nonsyn[diff].sum())}; novel non-synonymous: {int((novel & nonsyn).sum())}",
              f"  differences at sites in the top 10% of predicted variation-risk: {int(hi.sum())}; mean risk percentile of its differences: {np.nanmean(pct[diff]) if diff.any() else float('nan'):.2f} (0.50 = average site)",
              f"  nearest panel sequence differs at {100 * nn:.2f}% of sites; this is farther than {100 * float((ref_nn < nn).mean()):.0f}% of panel sequences are from their own nearest neighbour", ""]
with open(f"{OUT}/{tag}_isolate_differences.tsv", "w") as fh:
    fh.write("sequence\taln_col\tconsensus\tallele\tclass\tnovel_allele\tsite_status\trisk_percentile\n")
    for r in rows_iso: fh.write("\t".join(map(str, r)) + "\n")
lines += ["Notes: risk percentile ranks alignment columns of this virus by a model trained on 38 plant RNA viruses to predict which conserved positions later gain new alleles.",
          "It describes variation potential and novelty. It is NOT a validated predictor of whether an isolate will become epidemic (time-specific emergence was not predictable in leave-one-virus-out tests against shuffled-date controls)."]
open(f"{OUT}/{tag}_isolate_report.txt", "w").write("\n".join(lines)); print("\n".join(lines))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 3.2)); ax.plot(idx + 1, np.nan_to_num(pct, nan=0), color="#9aa5b1", lw=0.6)
    for r in rows_iso: ax.scatter(r[1], r[7], s=28 if r[5] else 10, color="#c0392b" if r[4] in ("nonsyn", "stop") else "#2e86c1", zorder=3)
    ax.set_xlabel("alignment column"); ax.set_ylabel("risk percentile"); ax.set_title(f"{name}: per-site variation risk (red = non-synonymous difference in the isolate, blue = other)")
    fig.tight_layout(); fig.savefig(f"{OUT}/{tag}_risk_map.png", dpi=140)
except Exception as e: print("plot skipped:", e)
print("outputs in", OUT, "prefix", tag)
