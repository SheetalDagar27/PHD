#!/usr/bin/env python3
"""Step 11a: summarise the 3SEQ recombination calls per virus and decide which viruses are testable.

recomb_detect.py saves the raw 3SEQ table for every virus. When nearly every sequence is flagged, a flag has no
power to discriminate, so this script reports, for each virus, the share of sequences flagged at three levels of
evidence, and checks whether that share tracks the number of sequences or the genetic diversity of the alignment
(both would point to sample size and lineage structure rather than recombination alone).

  any       3SEQ call at the corrected threshold used in the run (DS(p) < 0.05)
  moderate  DS(p) < 1e-6 and a recombinant segment of at least 500 nt
  strict    DS(p) < 1e-20 and a recombinant segment of at least 2000 nt

Viruses whose strict-tier prevalence is at most --max-frac (default 0.5) are called testable: removing those
sequences leaves at least half of the alignment. Exclusion lists for the testable viruses only are written to
<root>/11_recomb/exclude_strict/, so that recomb_sensitivity_v3.py --exclude <that folder> changes only them.

Inputs   <root>/11_recomb/<virus>/<id>.3s.rec.csv and <id>.clean.fasta      (from recomb_detect.py)
Outputs  <root>/11_recomb/recomb_prevalence.tsv          one row per virus
         <root>/11_recomb/recomb_prevalence.png          prevalence against sequences and diversity
         <root>/11_recomb/recomb_prevalence.txt          the printed summary
         <root>/11_recomb/exclude_strict/<virus>.txt     testable viruses only

Usage    python3 summarise_recomb.py [--root ~/PHD] [--max-frac 0.5]
"""
import os, re, csv, glob, argparse
import numpy as np

ap = argparse.ArgumentParser(description="Per-virus summary of 3SEQ recombination calls.")
ap.add_argument("--root", default=os.environ.get("PHDROOT", os.path.expanduser("~/PHD")))
ap.add_argument("--max-frac", type=float, default=0.5, help="largest strict-tier prevalence still called testable")
ap.add_argument("--maxpairs-seqs", type=int, default=80, help="sequences sampled for the diversity estimate")
args = ap.parse_args()
OUT = f"{args.root}/11_recomb"
TIERS = {"any": (0.05, 0), "moderate": (1e-6, 500), "strict": (1e-20, 2000)}
LUT = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"):
    LUT[ord(ch)] = i
    LUT[ord(ch.lower())] = i


def read_fa(path):
    recs, name, buf = [], None, []
    for line in open(path):
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(buf)))
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name is not None:
        recs.append((name, "".join(buf)))
    return recs


def children(csv_path):
    """Return {accession: (best DS(p), longest recombinant segment)} from one 3SEQ table."""
    lines = [ln for ln in open(csv_path).read().splitlines() if ln.strip()]
    if not lines:
        return {}
    rows = list(csv.reader(lines))
    h = rows[0]
    ci = h.index("C_name")
    pi = len(h) - 1 - h[::-1].index("DS(p)")          # the last DS(p) column has full precision
    li = h.index("min_rec_length")
    best = {}
    for r in rows[1:]:
        try:
            p, L = float(r[pi]), int(r[li])
        except (ValueError, IndexError):
            continue
        c = r[ci].split(".")[0]
        old = best.get(c, (1.0, 0))
        best[c] = (min(p, old[0]), max(L, old[1]))
    return best


def diversity(fasta, nmax, seed=0):
    """Mean pairwise p-distance over a random sample of sequences (columns with gaps or N skipped per pair)."""
    recs = read_fa(fasta)
    rng = np.random.default_rng(seed)
    if len(recs) > nmax:
        recs = [recs[i] for i in sorted(rng.choice(len(recs), nmax, replace=False))]
    A = np.array([LUT[np.frombuffer(s.encode(), np.uint8)] for _, s in recs])
    tot, cnt = 0.0, 0
    for i in range(len(A) - 1):
        ok = (A[i] < 4) & (A[i + 1:] < 4)
        diff = (A[i] != A[i + 1:]) & ok
        n = ok.sum(1)
        good = n > 0
        tot += (diff.sum(1)[good] / n[good]).sum()
        cnt += good.sum()
    return tot / cnt if cnt else float("nan")


rows, lines = [], []
os.makedirs(f"{OUT}/exclude_strict", exist_ok=True)
for old in glob.glob(f"{OUT}/exclude_strict/*.txt"):
    os.remove(old)                                     # lists are rebuilt from scratch on every run
vdirs = sorted(d for d in glob.glob(f"{OUT}/*/") if glob.glob(f"{d}*.3s.rec.csv"))
for d in vdirs:
    v = os.path.basename(d.rstrip("/"))
    vid = re.sub(r"[^A-Za-z0-9_.-]", "_", v)
    rec_csv, fa = f"{d}{vid}.3s.rec.csv", f"{d}{vid}.clean.fasta"
    if not os.path.exists(fa):
        print(f"{v}: missing {os.path.basename(fa)}, skipped")
        continue
    n = len(read_fa(fa))
    ch = children(rec_csv)
    row = dict(virus=v, n_seq=n, diversity=round(diversity(fa, args.maxpairs_seqs), 4))
    for t, (pmax, lmin) in TIERS.items():
        row[f"n_{t}"] = sum(1 for p, L in ch.values() if p < pmax and L >= lmin)
        row[f"frac_{t}"] = round(row[f"n_{t}"] / n, 4)
    row["testable"] = int(row["frac_strict"] <= args.max_frac)
    if row["testable"]:
        keep = sorted(c for c, (p, L) in ch.items() if p < TIERS["strict"][0] and L >= TIERS["strict"][1])
        open(f"{OUT}/exclude_strict/{v}.txt", "w").write("\n".join(keep) + ("\n" if keep else ""))
    rows.append(row)

if not rows:
    raise SystemExit(f"no 3SEQ results found under {OUT}")
cols = ["virus", "n_seq", "diversity", "n_any", "frac_any", "n_moderate", "frac_moderate", "n_strict", "frac_strict", "testable"]
with open(f"{OUT}/recomb_prevalence.tsv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
    w.writeheader()
    w.writerows(rows)

from scipy.stats import spearmanr
fr = lambda k: np.array([r[k] for r in rows], float)
n, dv = fr("n_seq"), fr("diversity")
lines.append(f"viruses summarised: {len(rows)}")
for t in TIERS:
    x = fr(f"frac_{t}")
    lines.append(f"  {t:9s} flagged: median {np.median(x):.2f}, range {x.min():.2f} to {x.max():.2f}, "
                 f">=90% in {int((x >= .9).sum())}, <=50% in {int((x <= .5).sum())} viruses")
lines.append("")
lines.append("Does the flagged share track sample size or diversity? (Spearman rank correlation across viruses)")
for t in ("any", "strict"):
    x = fr(f"frac_{t}")
    for lab, z in (("number of sequences", n), ("mean pairwise distance", dv)):
        rho, p = spearmanr(z, x)
        lines.append(f"  {t:7s} vs {lab:22s} rho = {rho:+.2f}, p = {p:.3g}")
test = [r["virus"] for r in rows if r["testable"]]
lines.append("")
lines.append(f"testable at strict tier (<= {args.max_frac:.0%} flagged): {len(test)} viruses")
lines.append("  " + ", ".join(test) if test else "  none")
lines.append("")
lines.append("A strong positive correlation with sequence number or diversity means the flag mainly reflects sample size and")
lines.append("lineage structure; it does not mean recombination is absent. 3SEQ assumes sampled parents and independent sequences.")
print("\n".join(lines))
open(f"{OUT}/recomb_prevalence.txt", "w").write("\n".join(lines) + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for a, (z, lab) in zip(ax, ((n, "Sequences analysed (n)"), (dv, "Mean pairwise distance"))):
    for k, c, m, nm in (("frac_any", "#7a7a7a", "o", "any call"), ("frac_strict", "#1b6ca8", "s", "strict")):
        a.scatter(z, fr(k) * 100, s=26, c=c, marker=m, label=nm, alpha=.85, edgecolor="white", linewidth=.5)
    a.set_xlabel(lab, fontsize=12)
    a.set_ylabel("Sequences flagged (%)", fontsize=12)
    a.tick_params(labelsize=11)
    a.set_ylim(-3, 105)
    a.grid(alpha=.25)
ax[0].set_xscale("log")
ax[0].legend(fontsize=11, frameon=False, loc="lower right")
fig.suptitle("3SEQ recombination calls per virus", fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUT}/recomb_prevalence.png", dpi=200)
print(f"\nsaved {OUT}/recomb_prevalence.tsv, .txt, .png and exclude_strict/")
