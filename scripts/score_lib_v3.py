#!/usr/bin/env python3
# Scoring functions used by score_isolate_v3.py and heldout_check_v3.py.
import joblib
from v3_common import *
conv = lambda rr: np.array([LUT[np.frombuffer(r[1].encode(), np.uint8)] for r in rr])
def panel_features(old):
    A = conv(old); n, L = A.shape; idx = np.arange(L)
    ann = get_annot(old); info = build_colinfo(ann[1], ann[2]) if ann else {}
    cp = np.stack([(A == b).sum(0) for b in range(4)]); covp = cp.sum(0) / n
    mono = ((cp > 0).sum(0) == 1) & (covp >= 0.5); apre = cp.argmax(0)
    poly = ((cp >= 2).sum(0) >= 2).astype(float); pidx = np.where(poly > 0)[0]
    cs = np.concatenate([[0], np.cumsum(poly)]); pos = np.searchsorted(pidx, idx)
    dist = np.minimum(np.abs(idx - pidx[np.clip(pos - 1, 0, len(pidx) - 1)]), np.abs(pidx[np.clip(pos, 0, len(pidx) - 1)] - idx))
    top = int(np.argmax([poly[idx % 3 == k].sum() for k in range(3)])); rel = (idx - top) % 3
    gcs = np.concatenate([[0], np.cumsum((apre == 1) | (apre == 2))])
    F = np.column_stack([wf(cs, 10, idx, L), wf(cs, 30, idx, L), wf(cs, 100, idx, L), np.log1p(dist), wf(gcs, 50, idx, L), idx / L, covp,
                         rel == 0, rel, apre == 0, apre == 1, apre == 2, apre == 3]).astype(float)
    G = np.zeros((L, len(SL.FANN))); H = np.zeros((L, len(AAF)))
    for c in range(L):
        inf = info.get(c)
        if inf is None: continue
        cols, ph, rev = inf; b = int(apre[c]); alts = [a for a in range(4) if a != b]; tsa = (b + 2) % 4
        cl = [alt_class(apre, cols, ph, rev, a) for a in alts]
        G[c, 0] = 1; G[c, 1 + ph] = 1; G[c, 4] = np.mean([x == "syn" for x in cl]); G[c, 7] = np.mean([x == "stop" for x in cl])
        G[c, 5] = float(alt_class(apre, cols, ph, rev, tsa) == "syn")
        G[c, 6] = np.mean([alt_class(apre, cols, ph, rev, a) == "syn" for a in alts if a != tsa])
        H[c] = aa_feats(apre, cols, ph, rev, b)
    X = np.hstack([F, G, H]); ref_idx = np.where(mono)[0]
    if len(ref_idx) < 20: return None
    for j in range(7): X[:, j] = np.searchsorted(np.sort(F[ref_idx, j]), F[:, j]) / len(ref_idx)
    return dict(A=A, n=n, L=L, idx=idx, ann=ann, info=info, cp=cp, covp=covp, mono=mono, apre=apre, G=G, X=X)
def site_risk(P, mdl):
    p = predict(mdl, P["X"]); cov_ok = P["covp"] >= 0.5
    pct = np.full(P["L"], np.nan); pct[cov_ok] = rankdata(p[cov_ok]) / cov_ok.sum()
    return p, pct
def isolate_metrics(P, b, pct):
    A, cp, idx, apre, info = P["A"], P["cp"], P["idx"], P["apre"], P["info"]
    cov_ok = P["covp"] >= 0.5; valid = (b < 4) & cov_ok; diff = valid & (b != apre); novel = diff & (cp[np.clip(b, 0, 3), idx] == 0)
    nonsyn = np.zeros(P["L"], bool); cls = {}
    for c in np.where(diff)[0]:
        inf = info.get(c); cl = alt_class(apre, inf[0], inf[1], inf[2], int(b[c])) if inf else "noncoding"; cls[c] = cl; nonsyn[c] = cl in ("nonsyn", "stop")
    ok = (A < 4) & (b < 4)[None, :]; mm = ((A != b[None, :]) & ok).sum(1) / np.maximum(1, ok.sum(1))
    return dict(valid=valid, diff=diff, novel=novel, nonsyn=nonsyn, cls=cls, nn=float(mm.min()))
