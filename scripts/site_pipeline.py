#!/usr/bin/env python3
# Design D, first version. Site-level new-allele model without codon annotation (13 features).
# Environment: NULL=1, FRAC, SUF
# Input : 02_aligned_fasta, 04_metadata
# Output: 07_ml_results/site_lovo<SUF>.csv
import os, re, csv, math, warnings, numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
R = os.path.expanduser("~/PHD"); ALN = f"{R}/02_aligned_fasta"; META = f"{R}/04_metadata"
SUF = os.environ.get("SUF", ""); NULL = bool(os.environ.get("NULL")); FRAC = float(os.environ.get("FRAC", "0.7"))
MAXN = 3000; rng = np.random.default_rng(7)
LUT = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"): LUT[ord(ch)] = i; LUT[ord(ch.lower())] = i
def dfrac(d):
    m = re.match(r"(\d{4})(?:-(\d{1,2}))?", d or "")
    return None if not m else int(m.group(1)) + ((int(m.group(2)) - 1) / 12 if m.group(2) else 0.0)
def base(a): return a.split(".")[0]
def choose_cutoff(alld, frac):
    best = None
    for Y in sorted({int(d) for d in alld})[1:]:
        pre = sum(d < Y for d in alld); post = len(alld) - pre
        if pre >= 15 and post >= 8:
            s = abs(pre / len(alld) - frac)
            if best is None or s < best[0]: best = (s, Y)
    return best[1] if best else None
def read_fasta(p):
    names, seqs = [], []
    for line in open(p):
        line = line.strip()
        if line.startswith(">"): names.append(line[1:].split()[0]); seqs.append([])
        elif line: seqs[-1].append(line)
    return names, np.array([LUT[np.frombuffer("".join(s).encode(), np.uint8)] for s in seqs])
def wf(cs, r, idx, L):
    lo = np.maximum(0, idx - r); hi = np.minimum(L, idx + r + 1)
    return (cs[hi] - cs[lo]) / (hi - lo)
FEATS = ["dens10","dens30","dens100","log_dist_poly","gc50","rel_pos","cov_pre","is_top_phase","rel_phase","base_A","base_C","base_G","base_T"]
XS, YS, VS = [], [], []
for fn in sorted(f for f in os.listdir(ALN) if f.endswith(".fasta")):
    v = fn[:-6]
    if not os.path.exists(f"{META}/{v}.tsv"): continue
    meta = {}
    for line in open(f"{META}/{v}.tsv"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 4: meta[base(t[1])] = dfrac(t[2])
    names, A = read_fasta(f"{ALN}/{fn}")
    d = np.array([meta[base(n)] if meta.get(base(n)) is not None else np.nan for n in names], float)
    ok = ~np.isnan(d); A = A[ok]; d = d[ok]
    Y = choose_cutoff(list(d), FRAC) if len(d) else None
    if Y is None: print("SKIPPED", v, "no valid cutoff"); continue
    pre = d < Y
    if NULL: pre = rng.permutation(pre)
    npre, npost = int(pre.sum()), int((~pre).sum()); L = A.shape[1]; idx = np.arange(L)
    cp = np.stack([(A[pre] == b).sum(0) for b in range(4)]); cq = np.stack([(A[~pre] == b).sum(0) for b in range(4)])
    covp, covq = cp.sum(0) / npre, cq.sum(0) / npost
    mono = ((cp > 0).sum(0) == 1) & (covp >= 0.5) & (covq >= 0.5)
    apre = cp.argmax(0); newc = cq.sum(0) - cq[apre, idx]
    keep = mono & (newc != 1)
    poly = ((cp >= 2).sum(0) >= 2).astype(float); pidx = np.where(poly > 0)[0]
    if keep.sum() < 100 or (newc[keep] >= 2).sum() < 5 or len(pidx) == 0: print("SKIPPED", v, "too few candidates"); continue
    cs = np.concatenate([[0], np.cumsum(poly)])
    pos = np.searchsorted(pidx, idx)
    dist = np.minimum(np.abs(idx - pidx[np.clip(pos - 1, 0, len(pidx) - 1)]), np.abs(pidx[np.clip(pos, 0, len(pidx) - 1)] - idx))
    top = int(np.argmax([poly[idx % 3 == k].sum() for k in range(3)])); rel = (idx - top) % 3
    gcs = np.concatenate([[0], np.cumsum((apre == 1) | (apre == 2))])
    F = np.column_stack([wf(cs, 10, idx, L), wf(cs, 30, idx, L), wf(cs, 100, idx, L), np.log1p(dist), wf(gcs, 50, idx, L), idx / L, covp,
                         rel == 0, rel, apre == 0, apre == 1, apre == 2, apre == 3]).astype(float)
    ci = np.where(keep)[0]
    if len(ci) > MAXN: ci = rng.choice(ci, MAXN, replace=False)
    X = F[ci]; y = (newc[ci] >= 2).astype(int)
    for j in range(7): X[:, j] = (rankdata(X[:, j]) - 0.5) / len(X)
    XS.append(X); YS.append(y); VS.append(np.full(len(y), v))
    print(f"{v:52s} cutoff={Y} pre={npre:4d} post={npost:4d} L={L:6d} candidates={len(ci):5d} positive_rate={y.mean():.3f}", flush=True)
X = np.vstack(XS); y = np.concatenate(YS); vir = np.concatenate(VS)
print(f"\nSITE DATASET{SUF}: n={len(y)} viruses={len(set(vir))} positives={int(y.sum())} ({y.mean():.3f})")
print("\nSINGLE-FEATURE BASELINES (mean per-virus AUC, viruses with AUC>0.5)")
for j, c in enumerate(FEATS):
    a = [roc_auc_score(y[vir == v], X[vir == v, j]) for v in dict.fromkeys(vir) if y[vir == v].sum() >= 5 and (1 - y[vir == v]).sum() >= 5 and X[vir == v, j].std() > 0]
    print(f"  {c:14s} {np.mean(a):.3f}  {sum(np.array(a) > .5)}/{len(a)}")
MODELS = {"LogReg": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
 "RF": lambda: RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=42),
 "GBM": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.08, random_state=42)}
print("\nLEAVE-ONE-VIRUS-OUT")
out = []
for mn, mf in MODELS.items():
    S_all, T_all, aucs, lifts = [], [], [], []
    for tv in dict.fromkeys(vir):
        te = vir == tv; tr = ~te
        mdl = mf().fit(X[tr], y[tr]); s = mdl.predict_proba(X[te])[:, 1]
        S_all += list(s); T_all += list(y[te])
        if y[te].sum() >= 5 and (1 - y[te]).sum() >= 5:
            aucs.append(roc_auc_score(y[te], s)); k = max(1, math.ceil(0.2 * te.sum()))
            lifts.append(y[te][np.argsort(-s)[:k]].mean() / y[te].mean())
    a = np.array(aucs)
    rec = dict(model=mn, auc_per_virus_mean=a.mean(), viruses_auc_gt_0_5=f"{int((a > .5).sum())}/{len(a)}", auc_pooled=roc_auc_score(T_all, S_all),
               avg_precision=average_precision_score(T_all, S_all), base_rate=float(np.mean(T_all)), lift_top20=float(np.mean(lifts)))
    out.append(rec); print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in rec.items()}, flush=True)
with open(f"{R}/07_ml_results/site_lovo{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved")
