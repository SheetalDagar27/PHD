#!/usr/bin/env python3
# Design B. Rising alleles. Polymorphic sites are labelled by whether the minor allele frequency rises by at
#   least 0.10 after the cutoff.
# Environment: NULL=1, FRAC, SUF
# Input : 02_aligned_fasta, 04_metadata
# Output: 07_ml_results/rising_lovo<SUF>.csv
import os, re, csv, math, warnings, numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
R = os.path.expanduser("~/PHD"); ALN = f"{R}/02_aligned_fasta"; META = f"{R}/04_metadata"
SUF = os.environ.get("SUF", ""); NULL = bool(os.environ.get("NULL")); FRAC = float(os.environ.get("FRAC", "0.7"))
MAXN = 4000; rng = np.random.default_rng(11)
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
FEATS = ["f_pre","f_last","delta_last_first","slope","age","since_last","n_countries","dens30","is_top_phase","rel_phase","is_transition","cov_pre"]
RANKED = [0, 1, 2, 3, 4, 5, 6, 7, 11]
XS, YS, VS = [], [], []
for fn in sorted(f for f in os.listdir(ALN) if f.endswith(".fasta")):
    v = fn[:-6]
    if not os.path.exists(f"{META}/{v}.tsv"): continue
    meta = {}
    for line in open(f"{META}/{v}.tsv"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 4: meta[base(t[1])] = (dfrac(t[2]), t[3])
    names, A = read_fasta(f"{ALN}/{fn}")
    d = np.array([meta[base(n)][0] if base(n) in meta and meta[base(n)][0] is not None else np.nan for n in names], float)
    cty = np.array([meta[base(n)][1] if base(n) in meta else "Unknown" for n in names])
    ok = ~np.isnan(d); A = A[ok]; d = d[ok]; cty = cty[ok]
    Y = choose_cutoff(list(d), FRAC) if len(d) else None
    if Y is None: print("SKIPPED", v, "no valid cutoff"); continue
    if NULL: d = rng.permutation(d)
    pre = d < Y; post = ~pre; npre, npost = int(pre.sum()), int(post.sum()); L = A.shape[1]; idx = np.arange(L)
    Ap, Aq, dp, ctp = A[pre], A[post], d[pre], cty[pre]
    cp = np.stack([(Ap == b).sum(0) for b in range(4)]); cq = np.stack([(Aq == b).sum(0) for b in range(4)]); nq = cq.sum(0)
    srt = np.argsort(-cp, axis=0); major, minor = srt[0], srt[1]
    cand = (cp[minor, idx] >= 3) & (cp.sum(0) / npre >= 0.5) & (nq >= max(10, 0.5 * npost))
    S = np.where(cand)[0]
    if len(S) < 100: print("SKIPPED", v, "too few polymorphic sites"); continue
    mn, mj = minor[S], major[S]
    M = Ap[:, S]; valid = M < 4; ind = (M == mn[None, :]) & valid
    order = np.argsort(dp, kind="stable"); n3 = max(1, npre // 3)
    def fr(rows): return ind[rows].sum(0) / np.maximum(1, valid[rows].sum(0))
    f_pre = ind.sum(0) / np.maximum(1, valid.sum(0)); f_first, f_last = fr(order[:n3]), fr(order[-n3:])
    dd = dp - dp.mean(); ic = ind - ind.mean(0)
    slope = (dd[:, None] * ic).sum(0) / (np.sqrt((dd ** 2).sum()) * np.sqrt((ic ** 2).sum(0)) + 1e-9)
    age = Y - np.where(ind, dp[:, None], np.inf).min(0); since = Y - np.where(ind, dp[:, None], -np.inf).max(0)
    nc = np.zeros(len(S))
    for c in set(ctp.tolist()) - {"Unknown", "", "*"}: nc += (ind & (ctp == c)[:, None]).any(0)
    poly = ((cp >= 2).sum(0) >= 2).astype(float); cs = np.concatenate([[0], np.cumsum(poly)])
    top = int(np.argmax([poly[idx % 3 == k].sum() for k in range(3)])); rel = (idx - top) % 3
    fq = (Aq[:, S] == mn[None, :]).sum(0) / nq[S]
    y = ((fq - f_pre) >= 0.10).astype(int)
    X = np.column_stack([f_pre, f_last, f_last - f_first, slope, age, since, nc, wf(cs, 30, idx, L)[S], rel[S] == 0, rel[S], (mj ^ mn) == 2, cp.sum(0)[S] / npre]).astype(float)
    if len(S) > MAXN: sel = rng.choice(len(S), MAXN, replace=False); X, y = X[sel], y[sel]
    for j in RANKED: X[:, j] = (rankdata(X[:, j]) - 0.5) / len(X)
    XS.append(X); YS.append(y); VS.append(np.full(len(y), v))
    print(f"{v:52s} cutoff={Y} pre={npre:4d} post={npost:4d} sites={len(y):5d} rising_rate={y.mean():.3f}", flush=True)
X = np.vstack(XS); y = np.concatenate(YS); vir = np.concatenate(VS)
print(f"\nRISING DATASET{SUF}: n={len(y)} viruses={len(set(vir))} rising={int(y.sum())} ({y.mean():.3f})")
print("\nSINGLE-FEATURE BASELINES (mean per-virus AUC, viruses with AUC>0.5)")
for j, c in enumerate(FEATS):
    a = [roc_auc_score(y[vir == v], X[vir == v, j]) for v in dict.fromkeys(vir) if y[vir == v].sum() >= 5 and (1 - y[vir == v]).sum() >= 5 and X[vir == v, j].std() > 0]
    print(f"  {c:18s} {np.mean(a):.3f}  {sum(np.array(a) > .5)}/{len(a)}")
MODELS = {"LogReg": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
 "RF": lambda: RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=42),
 "GBM": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.08, random_state=42)}
print("\nLEAVE-ONE-VIRUS-OUT")
out = []
for mn_, mf in MODELS.items():
    S_all, T_all, aucs, lifts = [], [], [], []
    for tv in dict.fromkeys(vir):
        te = vir == tv; tr = ~te
        mdl = mf().fit(X[tr], y[tr]); s = mdl.predict_proba(X[te])[:, 1]
        S_all += list(s); T_all += list(y[te])
        if y[te].sum() >= 5 and (1 - y[te]).sum() >= 5:
            aucs.append(roc_auc_score(y[te], s)); k = max(1, math.ceil(0.2 * te.sum()))
            lifts.append(y[te][np.argsort(-s)[:k]].mean() / y[te].mean())
    a = np.array(aucs)
    rec = dict(model=mn_, auc_per_virus_mean=a.mean(), viruses_auc_gt_0_5=f"{int((a > .5).sum())}/{len(a)}", auc_pooled=roc_auc_score(T_all, S_all),
               avg_precision=average_precision_score(T_all, S_all), base_rate=float(np.mean(T_all)), lift_top20=float(np.mean(lifts)))
    out.append(rec); print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in rec.items()}, flush=True)
with open(f"{R}/07_ml_results/rising_lovo{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved")
