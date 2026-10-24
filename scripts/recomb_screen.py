#!/usr/bin/env python3
# Quick recombination screen for each alignment. Tests whether nearby informative sites share more genealogical
#   correlation than randomly ordered sites (permutation test similar to the Phi test).
# The result only ranks viruses for confirmation with RDP5 or 3SEQ.
# Steps: sample up to --nseq sequences with 80% or more non-gap sites; keep informative sites; pairwise identity
#   at each site; mean correlation within --win neighbouring sites; permute site order --perms times; Benjamini-
#   Hochberg across viruses.
# Usage: python3 recomb_screen.py [--aln DIR] [--out FILE] [--nseq 100] [--perms 999] [--selftest]
import os, re, sys, csv, argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--aln", default=os.path.expanduser("~/PHD/02_aligned_fasta"))
ap.add_argument("--out", default=os.path.expanduser("~/PHD/07_ml_results/recomb_screen.csv"))
ap.add_argument("--nseq", type=int, default=100); ap.add_argument("--perms", type=int, default=999)
ap.add_argument("--win", type=int, default=100); ap.add_argument("--maxsites", type=int, default=3000)
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
LUT = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"): LUT[ord(ch)] = i; LUT[ord(ch.lower())] = i
def read_fa(p):
    recs, name, buf = [], None, []
    for line in open(p):
        if line.startswith(">"):
            if name is not None: recs.append((name, "".join(buf)))
            name, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if name is not None: recs.append((name, "".join(buf)))
    return recs
def phi_test(A, rng, nseq, perms, win, maxsites):
    # A: sequences x columns, values 0-3, 4 = gap or ambiguous
    cov = (A < 4).mean(1); A = A[cov >= 0.8]
    if len(A) < 12: return None
    if len(A) > nseq: A = A[rng.choice(len(A), nseq, replace=False)]
    ok = (A < 4).mean(0) >= 0.95; A = A[:, ok]
    cols = []
    for j in range(A.shape[1]):
        v = A[:, j]; v = v[v < 4]; c = np.bincount(v, minlength=4)
        if (c >= 2).sum() >= 2: cols.append(j)
    if len(cols) < 40: return dict(n_seq=len(A), n_inf=len(cols), phi=np.nan, perm_mean=np.nan, p=np.nan)
    A = A[:, cols].astype(int)
    for j in range(A.shape[1]):  # fill missing with the column majority
        m = A[:, j] == 4
        if m.any(): A[m, j] = np.bincount(A[~m, j], minlength=4).argmax()
    if A.shape[1] > maxsites:
        keep = np.sort(rng.choice(A.shape[1], maxsites, replace=False)); A = A[:, keep]
    n, S = A.shape; iu = np.triu_indices(n, 1)
    V = np.stack([(A[iu[0], j] == A[iu[1], j]).astype(np.float32) for j in range(S)])
    V -= V.mean(1, keepdims=True); sd = V.std(1); good = sd > 1e-6
    V = V[good]; S = V.shape[0]
    if S < 40: return dict(n_seq=n, n_inf=S, phi=np.nan, perm_mean=np.nan, p=np.nan)
    C = np.corrcoef(V); w = min(win, S // 4)
    def stat(order):
        return np.mean([C[order[:-k], order[k:]].mean() for k in range(1, w + 1)])
    obs = stat(np.arange(S)); pm = np.array([stat(rng.permutation(S)) for _ in range(perms)])
    return dict(n_seq=n, n_inf=S, phi=float(obs), perm_mean=float(pm.mean()), p=float((np.sum(pm >= obs) + 1) / (perms + 1)))
def bh(p):
    p = np.array(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p); q = p[ok]
    o = np.argsort(q); r = np.empty(len(q)); n = len(q)
    adj = q[o] * n / (np.arange(n) + 1); adj = np.minimum.accumulate(adj[::-1])[::-1]; r[o] = np.minimum(adj, 1); out[ok] = r
    return out
def simulate(rng, recomb, n=100, L=3000, mu=0.004):
    seqs = [rng.integers(0, 4, L)]
    for i in range(1, n):
        if recomb and i > 10 and rng.random() < 0.4:
            a, b = rng.choice(i, 2, replace=False); bp = rng.integers(200, L - 200)
            s = np.concatenate([seqs[a][:bp], seqs[b][bp:]])
        else: s = seqs[rng.integers(0, i)].copy()
        m = rng.random(L) < mu; s = s.copy(); s[m] = rng.integers(0, 4, m.sum()); seqs.append(s)
    return np.array(seqs)
if args.selftest:
    rng = np.random.default_rng(3)
    for lab, rc in (("clonal", False), ("with recombinants", True)):
        ps = [phi_test(simulate(rng, rc), rng, 100, 199, 100, 3000)["p"] for _ in range(12)]
        print(f"self-test {lab:18s} p-values: {np.round(ps, 3)}  fraction p<0.05: {np.mean(np.array(ps) < .05):.2f}")
    sys.exit()
rng = np.random.default_rng(11); rows = []
for fn in sorted(f for f in os.listdir(args.aln) if f.endswith(".fasta")):
    recs = read_fa(f"{args.aln}/{fn}")
    A = np.array([LUT[np.frombuffer(r[1].encode(), np.uint8)] for r in recs])
    r = phi_test(A, rng, args.nseq, args.perms, args.win, args.maxsites)
    v = fn[:-6]; n_all = len(recs)
    if r is None: print(f"{v:52s} too few sequences"); rows.append([v, n_all, 0, 0, "", "", ""]); continue
    print(f"{v:52s} n={n_all:4d} used={r['n_seq']:3d} informative={r['n_inf']:5d} phi={r['phi']:.4f} perm={r['perm_mean']:.4f} p={r['p']:.4f}", flush=True)
    rows.append([v, n_all, r["n_seq"], r["n_inf"], r["phi"], r["perm_mean"], r["p"]])
q = bh([x[6] if x[6] != "" else np.nan for x in rows])
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["virus", "n_total", "n_used", "n_informative", "phi", "perm_mean", "p", "q_BH", "flag_q<0.05"])
    for x, qq in zip(rows, q): w.writerow(x + [round(qq, 4) if not np.isnan(qq) else "", int(qq < 0.05) if not np.isnan(qq) else ""])
print(f"\nflagged (q<0.05): {int(np.nansum(q < 0.05))} of {int((~np.isnan(q)).sum())} viruses; saved {args.out}")
