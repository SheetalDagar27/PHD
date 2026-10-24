#!/usr/bin/env python3
# Tests whether genetic novelty before a cutoff year predicts later geographic spread of a haplotype.
# Unit    : haplotype with at least one isolate before the cutoff year.
# Novelty : (a) mutation differences from the pre-cutoff consensus, (b) distance to the nearest other pre-cutoff
#   haplotype.
# Label   : spread = 1 if at least --min_post later isolates (unique nearest haplotype) come from two or more
#   countries.
# Metric  : per-virus AUC, mean over viruses with bootstrap interval; control = dates shuffled within each virus.
# Decision rule fixed before running: real mean AUC > 0.55, interval excludes 0.5, real above the 95th
#   percentile of the control.
# Usage   : python3 novelty_spread_test.py [--net DIR] [--meta DIR] [--reps 20] [--min_post 3] [--frac 0.7]
#   [--cond] [--maxd_rel X] [--out FILE]
import os, re, sys, csv, argparse, warnings
import numpy as np
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--net", default=os.path.expanduser("~/PHD/05_mcan_networks"))
ap.add_argument("--meta", default=os.path.expanduser("~/PHD/04_metadata"))
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--min_post", type=int, default=3, help="min post-cutoff isolates for spread=1 (3 = pre-specified main analysis; 2 = exploratory)")
ap.add_argument("--frac", type=float, default=0.7, help="target fraction of isolates before the cutoff (robustness: 0.6, 0.8)")
ap.add_argument("--cond", action="store_true", help="CONFIRMATORY control: only haplotypes with >=min_post later isolates are scored; label = those isolates come from >=2 countries (removes the haplotype-territory artefact)")
ap.add_argument("--maxd_rel", type=float, default=None, help="CONTROL: a later isolate counts only if its distance to the nearest pre-cutoff haplotype is <= maxd_rel x median nearest-neighbour distance (true close relatives, not distant unsampled diversity)")
ap.add_argument("--out", default=os.path.expanduser("~/PHD/07_ml_results/novelty_spread.csv"))
args = ap.parse_args()
MUT = re.compile(r"(\d+)\((\w+):([^>]*)->([^)]*)\)")
BAD = {"", "NA", "N/A", "?", "-", "unknown", "Unknown", "missing"}
def dfrac(d):
    m = re.match(r"(\d{4})(?:-(\d{1,2}))?", d or "")
    return None if not m else int(m.group(1)) + ((int(m.group(2)) - 1) / 12 if m.group(2) else 0.0)
def base(a): return a.split(".")[0]
def choose_cutoff(alld, frac=0.7):
    best = None
    for Y in sorted({int(d) for d in alld})[1:]:
        pre = sum(d < Y for d in alld); post = len(alld) - pre
        if pre >= 15 and post >= 8:
            s = abs(pre / len(alld) - frac)
            if best is None or s < best[0]: best = (s, Y)
    return best[1] if best else None
def load(v):
    meta = {}
    for line in open(f"{args.meta}/{v}.tsv"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 4: meta[base(t[1])] = [dfrac(t[2]), t[3].strip()]
    haps = {}
    for line in open(f"{args.net}/{v}/Hap_out.tsv"):
        t = line.rstrip("\n").split("\t"); n = int(t[0].split("_")[1])
        accs = [a for a in t[1].split(";") if a]; raw = t[2] if len(t) > 2 else ""
        muts = [] if raw in ("", "N/A") else [(int(m[0]), m[3]) for m in MUT.findall(raw)]
        haps[n] = (accs, set(muts))
    return meta, haps
def analyse(v, meta, haps, rng, shuffle):
    if shuffle:
        ks = [k for k in meta if meta[k][0] is not None]
        for k, d in zip(ks, rng.permutation([meta[k][0] for k in ks])): meta[k][0] = d
    # isolate table: (haplotype, date, country)
    iso = [(n, meta[base(a)][0], meta[base(a)][1]) for n, (accs, S) in haps.items() for a in accs
           if base(a) in meta and meta[base(a)][0] is not None]
    if not iso: return None
    Y = choose_cutoff([d for _, d, _ in iso], args.frac)
    if Y is None: return None
    ids = sorted(haps); pos = {n: i for i, n in enumerate(ids)}
    universe = sorted({m for n in ids for m in haps[n][1]}); mi = {m: j for j, m in enumerate(universe)}
    M = np.zeros((len(ids), len(universe)), np.float32)
    for n in ids:
        for m in haps[n][1]: M[pos[n], mi[m]] = 1
    pre_iso = [(n, d, c) for n, d, c in iso if d < Y]; post_iso = [(n, d, c) for n, d, c in iso if d >= Y]
    npre = np.zeros(len(ids)); [npre.__setitem__(pos[n], npre[pos[n]] + 1) for n, _, _ in pre_iso]
    pre = np.where(npre > 0)[0]
    if len(pre) < 20 or len(post_iso) < 8: return None
    cons = (npre[pre] @ M[pre]) / npre[pre].sum() > 0.5
    n_cons = np.abs(M[pre] - cons.astype(np.float32)).sum(1)
    Mp = M[pre]; a = Mp.sum(1)
    D = a[:, None] + a[None, :] - 2 * Mp @ Mp.T; np.fill_diagonal(D, np.inf)
    n_nn = D.min(1)
    cnt = np.zeros(len(pre)); ctry = [set() for _ in pre]; prei = {p: i for i, p in enumerate(pre)}
    for n, d, c in post_iso:
        i0 = pos[n]
        if i0 in prei: tgt = prei[i0]
        else:
            dv = a + M[i0].sum() - 2 * Mp @ M[i0]; w = np.where(dv == dv.min())[0]
            if len(w) != 1: continue
            if args.maxd_rel is not None and dv.min() > args.maxd_rel * np.median(n_nn[np.isfinite(n_nn)]): continue
            tgt = int(w[0])
        cnt[tgt] += 1
        if c not in BAD: ctry[tgt].add(c)
    y = np.array([int(cnt[i] >= args.min_post and len(ctry[i]) >= 2) for i in range(len(pre))])
    keepmask = (cnt >= args.min_post) if args.cond else np.ones(len(pre), bool)
    res = dict(cutoff=Y, n_haps=len(pre), base_rate=y.mean())
    for tag, mask in (("single", (npre[pre] == 1) & keepmask), ("all", keepmask)):
        for nm, x in (("cons", n_cons), ("nn", n_nn), ("size", npre[pre])):
            ok = mask & np.isfinite(x)
            yy = y[ok]
            res[f"auc_{nm}_{tag}"] = roc_auc_score(yy, x[ok]) if ok.sum() >= 20 and yy.sum() >= 3 and (1 - yy).sum() >= 3 and x[ok].std() > 0 else np.nan
        res[f"n_{tag}"] = int(mask.sum()); res[f"pos_{tag}"] = int(y[mask].sum())
    return res
viruses = sorted(v for v in os.listdir(args.net) if os.path.exists(f"{args.net}/{v}/Hap_out.tsv") and os.path.exists(f"{args.meta}/{v}.tsv"))
KEYS = ["auc_cons_single", "auc_nn_single", "auc_size_single", "auc_cons_all", "auc_nn_all", "auc_size_all"]
def run(shuffle, seed):
    rng = np.random.default_rng(seed); rows = {}
    for v in viruses:
        meta, haps = load(v)
        r = analyse(v, meta, haps, rng, shuffle)
        if r: rows[v] = r
    return rows
def mean_of(rows, k):
    a = [r[k] for r in rows.values() if not np.isnan(r[k])]
    return (np.mean(a), len(a)) if a else (np.nan, 0)
real = run(False, 0)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["virus", "cutoff", "n_haps", "base_rate", "n_single", "pos_single"] + KEYS)
    for v, r in real.items(): w.writerow([v, r["cutoff"], r["n_haps"], round(r["base_rate"], 3), r["n_single"], r["pos_single"]] + [round(r[k], 3) for k in KEYS])
print(f"viruses analysed (real dates): {len(real)}")
rng_b = np.random.default_rng(1)
null = [run(True, 100 + i) for i in range(args.reps)]
print(f"\n{'measure':18s} {'real':>6s} {'viruses':>8s} {'95% CI over viruses':>22s} {'null mean':>10s} {'null 95th':>10s} {'AUC>0.5':>8s}")
for k in KEYS:
    a = np.array([r[k] for r in real.values() if not np.isnan(r[k])])
    if len(a) == 0: continue
    bs = [rng_b.choice(a, len(a)).mean() for _ in range(5000)]
    nm = np.array([mean_of(n, k)[0] for n in null]); nm = nm[~np.isnan(nm)]
    print(f"{k:18s} {a.mean():6.3f} {len(a):8d} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}] {nm.mean():10.3f} {np.percentile(nm, 95):10.3f} {int((a > .5).sum())}/{len(a)}")
print("\nDecision rule (fixed in advance): useful proxy only if real mean AUC > 0.55, CI excludes 0.5, and real > null 95th percentile.")
print("saved", args.out)
