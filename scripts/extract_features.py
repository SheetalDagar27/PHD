#!/usr/bin/env python3
# Step 5. Haplotype-level features (node position in the network, mutation counts, distances, spread over
#   countries).
# Input : 05_mcan_networks/<virus>/Hap_out.tsv, 04_metadata/<virus>.tsv
# Output: 06_features/all_features.csv (one row per haplotype)
import os, re, csv, statistics as st
from collections import Counter, defaultdict

ROOT = os.path.expanduser("~/PHD")
NET, META, OUT = (f"{ROOT}/{p}" for p in ("05_mcan_networks", "04_metadata", "06_features"))
os.makedirs(OUT, exist_ok=True)
MUT = re.compile(r"(\d+)\((\w+):([^>]*)->([^)]*)\)")
TS = {("A","G"), ("G","A"), ("C","T"), ("T","C")}

def dfrac(d):
    m = re.match(r"(\d{4})(?:-(\d{1,2}))?", d or "")
    if not m: return None
    return int(m.group(1)) + ((int(m.group(2)) - 1) / 12 if m.group(2) else 0.0)
def base(a): return a.split(".")[0]
def mean(x): return sum(x) / len(x) if x else 0.0
def sd(x): return st.pstdev(x) if len(x) > 1 else 0.0
def dist(A, B): return len(A) + len(B) - 2 * len(A & B)

def prim(ids, S, root):
    best = {i: (dist(S[i], S[root]), root) for i in ids if i != root}
    parent, order = {}, [root]
    while best:
        u = min(best, key=lambda k: best[k][0])
        d, p = best.pop(u)
        parent[u] = (p, d); order.append(u)
        Su = S[u]
        for w in best:
            dw = dist(Su, S[w])
            if dw < best[w][0]: best[w] = (dw, u)
    return parent, order

rows = []
for v in sorted(os.listdir(NET)):
    d = f"{NET}/{v}"
    if not os.path.exists(f"{d}/Hap_out.tsv"): continue
    meta = {}
    for line in open(f"{META}/{v}.tsv"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4: meta[base(p[1])] = (dfrac(p[2]), p[3])
    haps = {}
    for line in open(f"{d}/Hap_out.tsv"):
        p = line.rstrip("\n").split("\t")
        node = int(p[0].split("_")[1])
        accs = [a for a in p[1].split(";") if a]
        raw = p[2] if len(p) > 2 else ""
        muts = [] if raw in ("", "N/A") else [(int(m[0]), m[1], m[2], m[3]) for m in MUT.findall(raw)]
        haps[node] = (accs, muts)
    S = {n: set(h[1]) for n, h in haps.items()}
    ids = list(haps)
    root = next((n for n in ids if any(a.startswith("NC_") for a in haps[n][0])), None)
    if root is None: root = min(ids, key=lambda n: (len(S[n]), n))
    parent, order = prim(ids, S, root)
    children = defaultdict(list)
    for u, (p, dd) in parent.items(): children[p].append((u, dd))
    depth, plen = {root: 0}, {root: 0}
    for u in order[1:]:
        p, dd = parent[u]; depth[u] = depth[p] + 1; plen[u] = plen[p] + dd
    subseq = {n: len(haps[n][0]) for n in haps}
    subhap = {n: 1 for n in haps}
    for u in reversed(order[1:]):
        p = parent[u][0]; subseq[p] += subseq[u]; subhap[p] += subhap[u]
    nseq_v = sum(len(h[0]) for h in haps.values())
    vpos = max([m[0] for h in haps.values() for m in h[1]] or [1])
    alld = [x for x in (meta.get(base(a), (None,))[0] for h in haps.values() for a in h[0]) if x is not None]
    vmin, vmax = (min(alld), max(alld)) if alld else (None, None)
    maxdepth = max(depth.values())
    for n, (accs, muts) in haps.items():
        pset = S[parent[n][0]] if n in parent else set()
        mset = S[n]
        snps = [m for m in muts if m[1] == "SNP"]
        ts = sum(1 for m in snps if (m[2], m[3]) in TS)
        pos = [m[0] for m in muts]
        ds = [meta[base(a)][0] for a in accs if base(a) in meta and meta[base(a)][0] is not None]
        cs = Counter(meta[base(a)][1] for a in accs if base(a) in meta and meta[base(a)][1] not in ("Unknown", "", "*"))
        first = min(ds) if ds else None
        nbr = ([parent[n][1]] if n in parent else []) + [x[1] for x in children.get(n, [])]
        cd = [x[1] for x in children.get(n, [])]
        rows.append({
            "virus": v, "node": n, "is_root": int(n == root),
            "n_seqs": len(accs), "freq_in_virus": len(accs) / nseq_v,
            "n_mut": len(muts), "n_snp": len(snps),
            "n_indel": sum(1 for m in muts if m[1] != "SNP"),
            "ts_fraction": ts / len(snps) if snps else 0.0,
            "mean_pos_rel": mean(pos) / vpos if pos else 0.0,
            "sd_pos_rel": sd(pos) / vpos if pos else 0.0,
            "mut_density": len(muts) / vpos,
            "n_new_vs_parent": len(mset - pset), "n_lost_vs_parent": len(pset - mset),
            "parent_dist": parent[n][1] if n in parent else 0,
            "nn_dist": min(nbr) if nbr else 0,
            "mean_child_dist": mean(cd), "max_child_dist": max(cd) if cd else 0,
            "depth": depth[n], "depth_rel": depth[n] / maxdepth if maxdepth else 0.0,
            "path_len_from_root": plen[n],
            "n_children": len(children.get(n, [])), "is_leaf": int(not children.get(n)),
            "subtree_haps": subhap[n], "subtree_seqs": subseq[n],
            "n_countries": len(cs), "top_country_share": (max(cs.values()) / sum(cs.values())) if cs else 0.0,
            "virus_n_seqs": nseq_v, "virus_n_haps": len(haps), "virus_max_depth": maxdepth,
            "meta_first_date": first if first is not None else "",
            "meta_last_date": max(ds) if ds else "",
            "meta_rel_first": ((first - vmin) / (vmax - vmin + 1e-9)) if (first is not None and vmin is not None) else "",
            "meta_first_acc": accs[0] if accs else "",
            "meta_acc_prefixes": "|".join(sorted({a[:2] for a in accs})),
        })
with open(f"{OUT}/all_features.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} haplotype rows from {len({r['virus'] for r in rows})} viruses -> {OUT}/all_features.csv")
