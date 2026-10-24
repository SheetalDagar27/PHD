#!/usr/bin/env python3
# One-time patch that created hirisk_pipeline2.py from hirisk_pipeline.py (adds the mutation-class features).
#   Kept for the record.
import sys
p = sys.argv[1]; s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
rep('rng = np.random.default_rng(7)\n', '''rng = np.random.default_rng(7)
CL = {}
for line in open(f"{R}/09_annot/mutation_classes.tsv"):
    t = line.rstrip("\\n").split("\\t")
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
''')
rep('"n_mut", "age", "since_last"]', '"n_mut", "age", "since_last"] + IMPF')
rep('''        h = haps[n]; pdc = [(d, c) for d, c in h["dc"] if d < Y]; pdt = [d for d, c in pdc]''', '''        h = haps[n]; pdc = [(d, c) for d, c in h["dc"] if d < Y]; pdt = [d for d, c in pdc]
        ic = imp(v, S[i], S[parent[i][0]] if i in parent else set())''')
rep('age=Y - min(pdt), since_last=Y - max(pdt)))', 'age=Y - min(pdt), since_last=Y - max(pdt), **ic))')
rep('SETS = {"all": FEATS, "no_size":', 'SETS = {"impact_only": IMPF, "all": FEATS, "no_size":')
open(p, "w").write(s); print("patched")
