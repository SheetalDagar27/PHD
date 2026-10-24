#!/usr/bin/env python3
# Design A. Haplotype growth. Haplotypes seen before the cutoff year are scored by whether a new haplotype
#   appears next to them after the cutoff.
# Environment: NULL=1 (shuffled control), FRAC (share of isolates before the cutoff, default 0.7), SUF (output
#   suffix)
# Input : 05_mcan_networks, 04_metadata
# Output: 08_temporal/temporal_features<SUF>.csv, 07_ml_results/temporal_lovo<SUF>.csv
import os, re, csv, math, warnings, numpy as np
from collections import defaultdict
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
SUF = os.environ.get("SUF", "")
R = os.path.expanduser("~/PHD"); NET = f"{R}/05_mcan_networks"; META = f"{R}/04_metadata"
os.makedirs(f"{R}/08_temporal", exist_ok=True); os.makedirs(f"{R}/07_ml_results", exist_ok=True)
MUT = re.compile(r"(\d+)\((\w+):([^>]*)->([^)]*)\)"); TS = {("A","G"),("G","A"),("C","T"),("T","C")}
def dfrac(d):
    m = re.match(r"(\d{4})(?:-(\d{1,2}))?", d or "")
    return None if not m else int(m.group(1)) + ((int(m.group(2)) - 1) / 12 if m.group(2) else 0.0)
def base(a): return a.split(".")[0]
def choose_cutoff(alld):
    best = None
    for Y in sorted({int(d) for d in alld})[1:]:
        pre = sum(d < Y for d in alld); post = len(alld) - pre
        if pre >= 15 and post >= 8:
            s = abs(pre / len(alld) - float(os.environ.get("FRAC", "0.7")))
            if best is None or s < best[0]: best = (s, Y)
    return best[1] if best else None
def prim(D, r):
    n = len(D); inT = np.zeros(n, bool); best = D[r].astype(float).copy(); par = np.full(n, r); inT[r] = True
    order, parent = [r], {}
    for _ in range(n - 1):
        u = int(np.where(inT, np.inf, best).argmin()); parent[u] = (int(par[u]), int(D[par[u], u])); inT[u] = True; order.append(u)
        upd = (D[u] < best) & ~inT; best[upd] = D[u][upd]; par[upd] = u
    return parent, order
FEATS = ["n_pre","last_gap","first_gap","span","recent_frac","n_mut","parent_dist","nn_dist","knn5","depth","path_len","n_children","subtree_haps","mean_child_dist","ts_fraction","mean_pos_rel","sd_pos_rel","is_leaf"]
rows, skipped = [], []
for v in sorted(os.listdir(NET)):
    p = f"{NET}/{v}/Hap_out.tsv"
    if not os.path.exists(p): continue
    meta = {}
    for line in open(f"{META}/{v}.tsv"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 4: meta[base(t[1])] = dfrac(t[2])
    haps = {}
    for line in open(p):
        t = line.rstrip("\n").split("\t"); n = int(t[0].split("_")[1])
        accs = [a for a in t[1].split(";") if a]; raw = t[2] if len(t) > 2 else ""
        muts = [] if raw in ("", "N/A") else [(int(m[0]), m[1], m[2], m[3]) for m in MUT.findall(raw)]
        haps[n] = dict(accs=accs, muts=muts, S=set(muts), dates=[meta[base(a)] for a in accs if meta.get(base(a)) is not None])
    alld = [d for h in haps.values() for d in h["dates"]]
    Y = choose_cutoff(alld) if alld else None
    if Y is None: skipped.append((v, "no valid cutoff")); continue
    pre = [n for n, h in haps.items() if any(d < Y for d in h["dates"])]
    new = [n for n, h in haps.items() if h["dates"] and all(d >= Y for d in h["dates"])]
    if os.environ.get("NULL"):
        rng = np.random.default_rng(1); k = min(len(new), len(pre) - 10)
        if k >= 3:
            pn = set(rng.choice(pre, size=k, replace=False).tolist()); new = sorted(pn); pre = [n for n in pre if n not in pn]
    if len(pre) < 10 or len(new) < 3: skipped.append((v, f"pre_haps={len(pre)} new_haps={len(new)}")); continue
    m = len(pre); S = [haps[n]["S"] for n in pre]; D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m): D[i, j] = D[j, i] = len(S[i]) + len(S[j]) - 2 * len(S[i] & S[j])
    spawn = np.zeros(m)
    for n in new:
        Sn = haps[n]["S"]; dv = np.array([len(Sn) + len(s) - 2 * len(Sn & s) for s in S]); spawn[dv == dv.min()] += 1
    root = next((i for i, n in enumerate(pre) if any(a.startswith("NC_") for a in haps[n]["accs"])), None)
    if root is None: root = int(np.argmin([len(s) for s in S]))
    parent, order = prim(D, root)
    children = defaultdict(list)
    for u, (pp, dd) in parent.items(): children[pp].append(dd)
    depth, plen = {root: 0}, {root: 0}
    for u in order[1:]: pp, dd = parent[u]; depth[u] = depth[pp] + 1; plen[u] = plen[pp] + dd
    subh = {i: 1 for i in range(m)}
    for u in reversed(order[1:]): subh[parent[u][0]] += subh[u]
    Dm = D + np.diag([np.inf] * m); srt = np.sort(Dm, axis=1)[:, :min(5, m - 1)]
    vpos = max([mm[0] for n in pre for mm in haps[n]["muts"]] or [1])
    for i, n in enumerate(pre):
        h = haps[n]; pd = [d for d in h["dates"] if d < Y]; muts = h["muts"]
        snps = [x for x in muts if x[1] == "SNP"]; ts = sum(1 for x in snps if (x[2], x[3]) in TS); pos = [x[0] for x in muts]
        rows.append(dict(virus=v, node=n, cutoff=Y, n_pre_haps=m, n_new_haps=len(new), spawn=int(spawn[i] > 0), spawn_count=int(spawn[i]),
            persist=int(any(d >= Y for d in h["dates"])), n_pre=len(pd), last_gap=Y - max(pd), first_gap=Y - min(pd), span=max(pd) - min(pd),
            recent_frac=sum(d >= Y - 3 for d in pd) / len(pd), n_mut=len(muts), parent_dist=parent[i][1] if i in parent else 0,
            nn_dist=srt[i, 0], knn5=srt[i].mean(), depth=depth[i], path_len=plen[i], n_children=len(children.get(i, [])),
            subtree_haps=subh[i], mean_child_dist=float(np.mean(children[i])) if children.get(i) else 0.0,
            ts_fraction=ts / len(snps) if snps else 0.0, mean_pos_rel=float(np.mean(pos)) / vpos if pos else 0.0,
            sd_pos_rel=float(np.std(pos)) / vpos if len(pos) > 1 else 0.0, is_leaf=int(not children.get(i))))
    print(f"{v:52s} cutoff={Y} pre_haps={m:4d} new_haps={len(new):4d} spawn_rate={np.mean(spawn > 0):.2f}", flush=True)
for v, why in skipped: print("SKIPPED", v, why)
with open(f"{R}/08_temporal/temporal_features{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
y = np.array([r["spawn"] for r in rows]); vir = np.array([r["virus"] for r in rows])
X = np.zeros((len(rows), len(FEATS)))
for v in set(vir):
    idx = np.where(vir == v)[0]
    for j, c in enumerate(FEATS):
        x = np.array([float(rows[i][c]) for i in idx]); X[idx, j] = (rankdata(x) - 0.5) / len(x)
print(f"\nTEMPORAL DATASET: n={len(y)} viruses={len(set(vir))} spawn=1: {int(y.sum())} ({y.mean():.2f})")
print("\nSINGLE-FEATURE BASELINES (mean within-virus AUC, viruses with AUC>0.5)")
for j, c in enumerate(FEATS):
    a = [roc_auc_score(y[vir == v], X[vir == v, j]) for v in dict.fromkeys(vir) if len(set(y[vir == v])) == 2 and X[vir == v, j].std() > 0]
    print(f"  {c:16s} {np.mean(a):.3f}  {sum(np.array(a) > .5)}/{len(a)}")
MODELS = {"LogReg": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
 "SVM": lambda: SVC(kernel="rbf", class_weight="balanced"),
 "DTree": lambda: DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
 "RF": lambda: RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=42),
 "GBM": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)}
print("\nLEAVE-ONE-VIRUS-OUT")
out = []
for mn, mf in MODELS.items():
    S_all, T_all, aucs, lifts = [], [], [], []
    for tv in dict.fromkeys(vir):
        te = vir == tv; tr = ~te
        if len(set(y[tr])) < 2: continue
        mdl = mf().fit(X[tr], y[tr])
        s = mdl.predict_proba(X[te])[:, 1] if hasattr(mdl, "predict_proba") else mdl.decision_function(X[te])
        S_all += list(s); T_all += list(y[te])
        if len(set(y[te])) == 2:
            aucs.append(roc_auc_score(y[te], s)); k = max(1, math.ceil(0.2 * te.sum()))
            lifts.append(y[te][np.argsort(-s)[:k]].mean() / y[te].mean())
    a = np.array(aucs)
    rec = dict(model=mn, auc_per_virus_mean=a.mean(), viruses_auc_gt_0_5=f"{int((a > .5).sum())}/{len(a)}", auc_pooled=roc_auc_score(T_all, S_all),
               avg_precision=average_precision_score(T_all, S_all), base_rate=float(np.mean(T_all)), lift_top20=float(np.mean(lifts)))
    out.append(rec); print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in rec.items()}, flush=True)
with open(f"{R}/07_ml_results/temporal_lovo{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved")
