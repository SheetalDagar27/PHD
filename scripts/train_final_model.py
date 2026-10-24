#!/usr/bin/env python3
# Trains the version 1 site-risk model on all viruses (logistic regression and random forest).
# Input : 02_aligned_fasta, 04_metadata, 09_annot/genbank
# Output: 10_scorer/site_model.joblib
from site_lib import *
for fn in sorted(f for f in os.listdir(ALN) if f.endswith(".fasta")):
    v = fn[:-6]
    if not os.path.exists(f"{META}/{v}.tsv"): continue
    meta = {}
    for line in open(f"{META}/{v}.tsv"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 4: meta[base(t[1])] = dfrac(t[2])
    recs = read_fa(f"{ALN}/{fn}")
    names = [r[0].split()[0] for r in recs]; names = [re.split(r"[|]", n)[0] for n in names]
    A = np.array([LUT[np.frombuffer(r[1].encode(), np.uint8)] for r in recs])
    d = np.array([meta[base(n)] if meta.get(base(n)) is not None else np.nan for n in names], float)
    ok = ~np.isnan(d); A = A[ok]; d = d[ok]
    Y = choose_cutoff(list(d), FRAC) if len(d) else None
    if Y is None: print("SKIPPED", v, "no valid cutoff"); continue
    ann = get_annot(recs)
    if ann is None: print("SKIPPED", v, "no annotated reference"); continue
    info = build_colinfo(ann[1], ann[2]); del recs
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
    G = np.zeros((len(ci), len(FANN))); ns = np.zeros(len(ci), int)
    for r, c in enumerate(ci):
        inf = info.get(c)
        if inf is None: continue
        cols, ph, rev = inf; b = int(apre[c]); alts = [a for a in range(4) if a != b]
        cl = [alt_class(apre, cols, ph, rev, a) for a in alts]; tsa = (b + 2) % 4
        G[r, 0] = 1; G[r, 1 + ph] = 1; G[r, 4] = np.mean([x == "syn" for x in cl]); G[r, 7] = np.mean([x == "stop" for x in cl])
        G[r, 5] = float(alt_class(apre, cols, ph, rev, tsa) == "syn")
        G[r, 6] = np.mean([alt_class(apre, cols, ph, rev, a) == "syn" for a in alts if a != tsa])
        if newc[c] >= 2:
            q = cq[:, c].astype(float).copy(); q[b] = -1; na = int(q.argmax())
            ns[r] = int(alt_class(apre, cols, ph, rev, na) != "syn")
    X = np.hstack([F[ci], G]); y = (newc[ci] >= 2).astype(int)
    for j in range(7): X[:, j] = (rankdata(X[:, j]) - 0.5) / len(X)
    XS.append(X); YS.append(y); VS.append(np.full(len(y), v)); NS.append(ns * y)
    print(f"{v:52s} cutoff={Y} pre={npre:4d} post={npost:4d} L={L:6d} candidates={len(ci):5d} coding={G[:,0].mean():.2f} positive_rate={y.mean():.3f} ref={ann[0]}", flush=True)
import joblib
X = np.vstack(XS); y = np.concatenate(YS)
print(f"TRAINING DATA: n={len(y)} positives={int(y.sum())} viruses={len(set(np.concatenate(VS)))}")
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)
rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=42).fit(X, y)
os.makedirs(f"{R}/10_scorer", exist_ok=True)
joblib.dump(dict(lr=lr, rf=rf, feats=FEATS, n_sites=len(y), n_pos=int(y.sum())), f"{R}/10_scorer/site_model.joblib")
print("saved model ->", f"{R}/10_scorer/site_model.joblib")
