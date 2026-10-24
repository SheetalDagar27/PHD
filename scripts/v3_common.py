#!/usr/bin/env python3
# Shared code for version 3: builds the training set (same candidate sites and labels as version 1) and adds the
#   three amino-acid features.
# Input is read from ~/PHD (PHDROOT overrides); output is written under ~/PHD/v3 (V3DIR overrides).
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from site_lib import *            # unchanged copy of the v1 library (paths, LUT, dfrac, choose_cutoff, get_annot, ...)
import site_lib as SL
V3 = os.environ.get("V3DIR", f"{R}/v3"); OUT = f"{V3}/10_scorer_v3"; RES = f"{V3}/results"
for _d in (OUT, RES): os.makedirs(_d, exist_ok=True)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fam_def.py")).read())   # FAMS, fam()
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
VOL = dict(G=60.1, A=88.6, S=89.0, C=108.5, D=111.1, P=112.7, N=114.1, T=116.1, E=138.4, V=140.0, Q=143.8, H=153.2, M=162.9, I=166.7, L=166.7, K=168.6, R=173.4, F=189.9, Y=193.6, W=227.8)
CHG = dict(K=1, R=1, D=-1, E=-1)
AAF = ["mean_dKD", "mean_dVol", "frac_charge"]
ALLF = SL.FEATS + AAF
def aa_feats(apre, cols, ph, rev, b):
    bb = [int(apre[c]) for c in cols]
    if rev: bb = [3 - x for x in bb]
    bq = 3 - b if rev else b
    x = CT["".join("ACGT"[i] for i in bb)]
    dk, dv, ch = [], [], []
    for a in range(4):
        if a == bq: continue
        mt = bb[:]; mt[ph] = a; y = CT["".join("ACGT"[i] for i in mt)]
        if y == x or y == "*" or x == "*": continue
        dk.append(abs(KD[x] - KD[y]) / 9.0); dv.append(abs(VOL[x] - VOL[y]) / 170.0); ch.append(float(CHG.get(x, 0) != CHG.get(y, 0)))
    return (np.mean(dk), np.mean(dv), np.mean(ch)) if dk else (0.0, 0.0, 0.0)

def build_training_data(null=False, seed=7):
    # candidate sites: conserved before the cutoff; label = new allele in at least 2 later sequences
    rng = np.random.default_rng(seed); XS, YS, VS, NS = [], [], [], []
    for fn in sorted(f for f in os.listdir(SL.ALN) if f.endswith(".fasta")):
        v = fn[:-6]
        if not os.path.exists(f"{SL.META}/{v}.tsv"): continue
        meta = {}
        for line in open(f"{SL.META}/{v}.tsv"):
            t = line.rstrip("\n").split("\t")
            if len(t) >= 4: meta[base(t[1])] = dfrac(t[2])
        recs = read_fa(f"{SL.ALN}/{fn}")
        names = [re.split(r"[|]", r[0].split()[0])[0] for r in recs]
        A = np.array([LUT[np.frombuffer(r[1].encode(), np.uint8)] for r in recs])
        d = np.array([meta[base(n)] if meta.get(base(n)) is not None else np.nan for n in names], float)
        ok = ~np.isnan(d); A = A[ok]; d = d[ok]
        Y = choose_cutoff(list(d), FRAC) if len(d) else None
        if Y is None: continue
        ann = get_annot(recs)
        if ann is None: continue
        info = build_colinfo(ann[1], ann[2]); del recs
        pre = d < Y
        if null: pre = rng.permutation(pre)
        npre, npost = int(pre.sum()), int((~pre).sum()); L = A.shape[1]; idx = np.arange(L)
        cp = np.stack([(A[pre] == b).sum(0) for b in range(4)]); cq = np.stack([(A[~pre] == b).sum(0) for b in range(4)])
        covp, covq = cp.sum(0) / npre, cq.sum(0) / npost
        mono = ((cp > 0).sum(0) == 1) & (covp >= 0.5) & (covq >= 0.5)
        apre = cp.argmax(0); newc = cq.sum(0) - cq[apre, idx]; keep = mono & (newc != 1)
        poly = ((cp >= 2).sum(0) >= 2).astype(float); pidx = np.where(poly > 0)[0]
        if keep.sum() < 100 or (newc[keep] >= 2).sum() < 5 or len(pidx) == 0: continue
        cs = np.concatenate([[0], np.cumsum(poly)]); pos = np.searchsorted(pidx, idx)
        dist = np.minimum(np.abs(idx - pidx[np.clip(pos - 1, 0, len(pidx) - 1)]), np.abs(pidx[np.clip(pos, 0, len(pidx) - 1)] - idx))
        top = int(np.argmax([poly[idx % 3 == k].sum() for k in range(3)])); rel = (idx - top) % 3
        gcs = np.concatenate([[0], np.cumsum((apre == 1) | (apre == 2))])
        F = np.column_stack([wf(cs, 10, idx, L), wf(cs, 30, idx, L), wf(cs, 100, idx, L), np.log1p(dist), wf(gcs, 50, idx, L), idx / L, covp,
                             rel == 0, rel, apre == 0, apre == 1, apre == 2, apre == 3]).astype(float)
        ci = np.where(keep)[0]
        if len(ci) > MAXN: ci = rng.choice(ci, MAXN, replace=False)
        G = np.zeros((len(ci), len(SL.FANN))); H = np.zeros((len(ci), len(AAF))); ns = np.zeros(len(ci), int)
        for r, c in enumerate(ci):
            inf = info.get(c)
            if inf is None: continue
            cols, ph, rev = inf; b = int(apre[c]); alts = [a for a in range(4) if a != b]
            cl = [alt_class(apre, cols, ph, rev, a) for a in alts]; tsa = (b + 2) % 4
            G[r, 0] = 1; G[r, 1 + ph] = 1; G[r, 4] = np.mean([x == "syn" for x in cl]); G[r, 7] = np.mean([x == "stop" for x in cl])
            G[r, 5] = float(alt_class(apre, cols, ph, rev, tsa) == "syn")
            G[r, 6] = np.mean([alt_class(apre, cols, ph, rev, a) == "syn" for a in alts if a != tsa])
            H[r] = aa_feats(apre, cols, ph, rev, b)
            if newc[c] >= 2:
                q = cq[:, c].astype(float).copy(); q[b] = -1; na = int(q.argmax()); ns[r] = int(alt_class(apre, cols, ph, rev, na) != "syn")
        X = np.hstack([F[ci], G, H]); y = (newc[ci] >= 2).astype(int)
        for j in range(7): X[:, j] = (rankdata(X[:, j]) - 0.5) / len(X)
        XS.append(X); YS.append(y); VS.append(np.full(len(y), v)); NS.append(ns * y)
    return np.vstack(XS), np.concatenate(YS), np.concatenate(VS), np.concatenate(NS)

def make_models():
    return dict(lr=LogisticRegression(max_iter=2000, class_weight="balanced"),
                rf=RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=42))
def predict(mdl, X):
    return np.mean([mdl[k].predict_proba(X)[:, 1] for k in mdl["use"]], axis=0)
