#!/usr/bin/env python3
# Design C, final version. Adds leave-one-family-out testing on top of the leave-one-virus-out test.
# Environment: NULL=1, SUF
# Output: 08_temporal/hirisk_features<SUF>.csv, 07_ml_results/hirisk_lovo<SUF>.csv
import os, re, csv, math, warnings, numpy as np
from collections import defaultdict
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
R = os.environ.get("PHDROOT", os.path.expanduser("~/PHD")); NET = f"{R}/05_mcan_networks"; META = f"{R}/04_metadata"
SUF = os.environ.get("SUF", ""); NULL = os.environ.get("NULL", "") == "1"
rng = np.random.default_rng(7)
FAMS = [("Bean common mosaic","Potyviridae"),("Bean yellow mosaic","Potyviridae"),("Cassava brown streak","Potyviridae"),("Chilli veinal","Potyviridae"),
 ("Leek yellow stripe","Potyviridae"),("Onion yellow dwarf","Potyviridae"),("Papaya ringspot","Potyviridae"),("Plum pox","Potyviridae"),
 ("Potato virus A","Potyviridae"),("Potato virus V","Potyviridae"),("Potato virus Y","Potyviridae"),("Soybean mosaic","Potyviridae"),
 ("Sugarcane mosaic","Potyviridae"),("Sweet potato feathery","Potyviridae"),("Turnip mosaic","Potyviridae"),("Watermelon mosaic","Potyviridae"),
 ("Wheat streak","Potyviridae"),("Zucchini yellow","Potyviridae"),("Garlic common latent","Betaflexiviridae"),("Potato virus S","Betaflexiviridae"),
 ("Grapevine berry inner","Betaflexiviridae"),("Grapevine Pinot gris","Betaflexiviridae"),("Grapevine rupestris stem","Betaflexiviridae"),
 ("Grapevine virus A","Betaflexiviridae"),("Cucumber green mottle","Virgaviridae"),("Pepper mild mottle","Virgaviridae"),("Tobacco mosaic","Virgaviridae"),
 ("Tomato brown rugose","Virgaviridae"),("Tomato mosaic","Virgaviridae"),("Citrus tristeza","Closteroviridae"),("Grapevine leafroll","Closteroviridae"),
 ("Cucurbit aphid","Solemoviridae"),("Potato leafroll","Solemoviridae"),("Turnip yellows","Solemoviridae"),("Rice yellow mottle","Solemoviridae"),
 ("Pepino mosaic","Alphaflexiviridae"),("Potato virus X","Alphaflexiviridae"),("Citrus yellow vein","Alphaflexiviridae"),
 ("Barley yellow dwarf","Tombusviridae"),("Grapevine rupestris vein","Tymoviridae")]
def fam(v): return next((f for k, f in FAMS if v.startswith(k)), v)
CL = {}
for line in open(f"{R}/09_annot/mutation_classes.tsv"):
    t = line.rstrip("\n").split("\t")
    if t[0] != "virus": CL[(t[0], int(t[1]), t[4])] = t[5]
IMPF = ["n_nonsyn", "n_syn", "frac_nonsyn", "nonsyn_ratio", "new_nonsyn", "n_gap"]
def imp(v, Si, Sp):
    c = {"nonsyn": 0, "syn": 0, "gap": 0}; nn = 0
    for m in Si:
        k = CL.get((v, m[0], m[3]), "?"); k = "nonsyn" if k in ("nonsyn", "stop") else k
        if m[3] == "*": k = "gap"
        if k in c:
            c[k] += 1
            if k == "nonsyn" and m not in Sp: nn += 1
    return dict(n_nonsyn=c["nonsyn"], n_syn=c["syn"], frac_nonsyn=c["nonsyn"] / max(1, c["nonsyn"] + c["syn"]),
                nonsyn_ratio=(c["nonsyn"] + 1) / (c["syn"] + 1), new_nonsyn=nn, n_gap=c["gap"])
os.makedirs(f"{R}/08_temporal", exist_ok=True); os.makedirs(f"{R}/07_ml_results", exist_ok=True)
MUT = re.compile(r"(\d+)\((\w+):([^>]*)->([^)]*)\)")
def dfrac(d):
    m = re.match(r"(\d{4})(?:-(\d{1,2}))?", d or "")
    return None if not m else int(m.group(1)) + ((int(m.group(2)) - 1) / 12 if m.group(2) else 0.0)
def base(a): return a.split(".")[0]
def choose_cutoff(alld):
    best = None
    for Y in sorted({int(d) for d in alld})[1:]:
        pre = sum(d < Y for d in alld); post = len(alld) - pre
        if pre >= 15 and post >= 8:
            s = abs(pre / len(alld) - 0.7)
            if best is None or s < best[0]: best = (s, Y)
    return best[1] if best else None
def prim(D, r):
    n = len(D); inT = np.zeros(n, bool); best = D[r].astype(float).copy(); par = np.full(n, r); inT[r] = True
    order, parent = [r], {}
    for _ in range(n - 1):
        u = int(np.where(inT, np.inf, best).argmin()); parent[u] = (int(par[u]), int(D[par[u], u])); inT[u] = True; order.append(u)
        upd = (D[u] < best) & ~inT; best[upd] = D[u][upd]; par[upd] = u
    return parent, order
def entropy(cs):
    cs = [c for c in cs if c]
    if not cs: return 0.0
    _, k = np.unique(cs, return_counts=True); p = k / k.sum()
    return float(-(p * np.log(p)).sum())
BAD = {"", "NA", "N/A", "?", "-", "unknown", "Unknown", "missing"}
FEATS = ["node_size", "out_degree", "depth", "weighted_depth", "betweenness", "geo_entropy", "n_countries",
         "growth_ratio", "parent_dist", "nn_dist", "knn5", "subtree_haps", "n_mut", "age", "since_last"] + IMPF
rows, skipped = [], []
for v in sorted(os.listdir(NET)):
    p = f"{NET}/{v}/Hap_out.tsv"
    if not os.path.exists(p): continue
    meta = {}
    for line in open(f"{META}/{v}.tsv"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 4: meta[base(t[1])] = [dfrac(t[2]), t[3].strip()]
    if NULL:
        ks = [k for k in meta if meta[k][0] is not None]; ds = [meta[k][0] for k in ks]
        for k, d in zip(ks, rng.permutation(ds)): meta[k][0] = d
    haps = {}
    for line in open(p):
        t = line.rstrip("\n").split("\t"); n = int(t[0].split("_")[1])
        accs = [a for a in t[1].split(";") if a]; raw = t[2] if len(t) > 2 else ""
        muts = [] if raw in ("", "N/A") else [(int(m[0]), m[1], m[2], m[3]) for m in MUT.findall(raw)]
        dc = [(meta[base(a)][0], meta[base(a)][1]) for a in accs if base(a) in meta and meta[base(a)][0] is not None]
        haps[n] = dict(accs=accs, S=set(muts), dc=dc)
    alld = [d for h in haps.values() for d, c in h["dc"]]
    Y = choose_cutoff(alld) if alld else None
    if Y is None: skipped.append((v, "no valid cutoff")); continue
    pre = [n for n, h in haps.items() if any(d < Y for d, c in h["dc"])]
    new = [n for n, h in haps.items() if h["dc"] and all(d >= Y for d, c in h["dc"])]
    if len(pre) < 10: skipped.append((v, f"pre_haps={len(pre)}")); continue
    m = len(pre); S = [haps[n]["S"] for n in pre]; D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m): D[i, j] = D[j, i] = len(S[i]) + len(S[j]) - 2 * len(S[i] & S[j])
    pre_c = np.array([sum(d < Y for d, c in haps[n]["dc"]) for n in pre], float)
    post_c = np.array([sum(d >= Y for d, c in haps[n]["dc"]) for n in pre], float)
    for n in new:
        Sn = haps[n]["S"]; dv = np.array([len(Sn) + len(s) - 2 * len(Sn & s) for s in S]); w = dv == dv.min()
        post_c[w] += len(haps[n]["dc"]) / w.sum()
    Npre, Npost = pre_c.sum(), post_c.sum()
    root = next((i for i, n in enumerate(pre) if any(a.startswith("NC_") for a in haps[n]["accs"])), None)
    if root is None: root = int(np.argmin([len(s) for s in S]))
    parent, order = prim(D, root)
    children = defaultdict(list)
    for u, (pp, dd) in parent.items(): children[pp].append(dd)
    depth, plen = {root: 0}, {root: 0}
    for u in order[1:]: pp, dd = parent[u]; depth[u] = depth[pp] + 1; plen[u] = plen[pp] + dd
    subh = {i: 1 for i in range(m)}
    for u in reversed(order[1:]): subh[parent[u][0]] += subh[u]
    comp = defaultdict(float)
    for u in range(m):
        sizes = [subh[c] for c, (pp, dd) in parent.items() if pp == u]
        if u != root: sizes.append(m - subh[u])
        comp[u] = ((m - 1) ** 2 - sum(s * s for s in sizes)) / 2 / max(1, (m - 1) * (m - 2) / 2)
    Dm = D + np.diag([np.inf] * m); srt = np.sort(Dm, axis=1)[:, :min(5, m - 1)]
    for i, n in enumerate(pre):
        h = haps[n]; pdc = [(d, c) for d, c in h["dc"] if d < Y]; pdt = [d for d, c in pdc]
        ic = imp(v, S[i], S[parent[i][0]] if i in parent else set())
        cs = [c for d, c in pdc if c not in BAD]
        last1 = sum(Y - 1 <= d < Y for d in pdt); prev1 = sum(Y - 2 <= d < Y - 1 for d in pdt)
        fpre = pre_c[i] / Npre; fpost = post_c[i] / Npost if Npost else 0.0
        grow = int(post_c[i] >= 3 and fpost >= 1.5 * fpre)
        rows.append(dict(virus=v, node=n, cutoff=Y, grow=grow, post_n=post_c[i], node_size=pre_c[i],
            out_degree=len(children.get(i, [])), depth=depth[i], weighted_depth=plen[i], betweenness=comp[i],
            geo_entropy=entropy(cs), n_countries=len(set(cs)), growth_ratio=(last1 + 1) / (prev1 + 1),
            parent_dist=parent[i][1] if i in parent else 0, nn_dist=srt[i, 0], knn5=srt[i].mean(),
            subtree_haps=subh[i], n_mut=len(h["S"]), age=Y - min(pdt), since_last=Y - max(pdt), **ic))
    print(f"{v:52s} cutoff={Y} pre_haps={m:4d} grow_rate={np.mean([r['grow'] for r in rows if r['virus']==v]):.2f}", flush=True)
for v, why in skipped: print("SKIPPED", v, why)
with open(f"{R}/08_temporal/hirisk_features{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
y = np.array([r["grow"] for r in rows]); vir = np.array([r["virus"] for r in rows])
X = np.zeros((len(rows), len(FEATS)))
for v in set(vir):
    idx = np.where(vir == v)[0]
    for j, c in enumerate(FEATS):
        x = np.array([float(rows[i][c]) for i in idx]); X[idx, j] = (rankdata(x) - 0.5) / len(x)
print(f"\nHIRISK DATASET{SUF}: n={len(y)} viruses={len(set(vir))} grow=1: {int(y.sum())} ({y.mean():.3f})")
print("\nSINGLE-FEATURE BASELINES (mean per-virus AUC, viruses with AUC>0.5)")
for j, c in enumerate(FEATS):
    a = [roc_auc_score(y[vir == v], X[vir == v, j]) for v in dict.fromkeys(vir) if len(set(y[vir == v])) == 2 and X[vir == v, j].std() > 0]
    print(f"  {c:16s} {np.mean(a):.3f}  {sum(np.array(a) > .5)}/{len(a)}")
MODELS = {"LogReg": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
 "SVM": lambda: SVC(kernel="rbf", class_weight="balanced"),
 "NaiveBayes": lambda: GaussianNB(),
 "ANN": lambda: MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=400, early_stopping=True, random_state=42),
 "DTree": lambda: DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
 "RF": lambda: RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=42),
 "GBM": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42)}
SETS = {"impact_only": IMPF, "all": FEATS, "no_size": [c for c in FEATS if c not in ("node_size", "growth_ratio", "n_countries", "geo_entropy")]}
out = []
for sn, fs in SETS.items():
    cols = [FEATS.index(c) for c in fs]; Xs = X[:, cols]
    print(f"\nLEAVE-ONE-FAMILY-OUT [{sn}]")
    grp = np.array([fam(v) for v in vir])
    for mn, mf in MODELS.items():
        S_all, T_all, aucs, lifts = [], [], [], []
        for tf in dict.fromkeys(grp):
            tem = grp == tf; tr = ~tem
            if len(set(y[tr])) < 2: continue
            mdl = mf().fit(Xs[tr], y[tr])
            sf = mdl.predict_proba(Xs[tem])[:, 1] if hasattr(mdl, "predict_proba") else mdl.decision_function(Xs[tem])
            idxf = np.where(tem)[0]; S_all += list(sf); T_all += list(y[tem])
            for tv in dict.fromkeys(vir[tem]):
                m2 = vir[idxf] == tv; yt = y[idxf][m2]; s = sf[m2]
                if len(set(yt)) == 2:
                    aucs.append(roc_auc_score(yt, s)); k = max(1, math.ceil(0.2 * m2.sum()))
                    lifts.append(yt[np.argsort(-s)[:k]].mean() / yt.mean())
        a = np.array(aucs); S_all = np.array(S_all); T_all = np.array(T_all)
        rec = dict(set=sn, model=mn, auc_per_virus_mean=a.mean(), viruses_auc_gt_0_5=f"{int((a > .5).sum())}/{len(a)}", auc_pooled=roc_auc_score(T_all, S_all),
                   avg_precision=average_precision_score(T_all, S_all), base_rate=float(T_all.mean()), lift_top20=float(np.mean(lifts)))
        out.append(rec); print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in rec.items()}, flush=True)
with open(f"{R}/07_ml_results/hirisk_lofo{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("saved")
