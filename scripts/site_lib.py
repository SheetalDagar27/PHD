#!/usr/bin/env python3
# Shared code for the site-level model: alignment reading, cutoff choice, window features, codon information of
#   each alignment column.
import os, re, csv, math, warnings, numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from annot_lib import read_fa, fetch, parse_gb, cds_positions, CT
warnings.filterwarnings("ignore")
R = os.environ.get("PHDROOT", os.path.expanduser("~/PHD")); ALN = f"{R}/02_aligned_fasta"; META = f"{R}/04_metadata"
SUF = os.environ.get("SUF", ""); NULL = bool(os.environ.get("NULL")); FRAC = float(os.environ.get("FRAC", "0.7"))
MAXN = 3000; rng = np.random.default_rng(7)
os.makedirs(f"{R}/07_ml_results", exist_ok=True)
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
def wf(cs, r, idx, L):
    lo = np.maximum(0, idx - r); hi = np.minimum(L, idx + r + 1)
    return (cs[hi] - cs[lo]) / (hi - lo)
def get_annot(recs):
    nc = [r for r in recs if r[0].startswith("NC_")]
    oth = sorted([r for r in recs if not r[0].startswith("NC_") and re.match(r"^[A-Z]{1,2}_?\d+", r[0])], key=lambda r: -len(r[1].replace("-", "")))[:12]
    for cand in nc[:1] + oth:
        a0 = re.split(r"[\s|]", cand[0])[0]
        try: gbp = fetch(a0)
        except Exception: continue
        cds, gseq = parse_gb(gbp)
        if not cds: continue
        ung = cand[1].replace("-", ""); n = min(len(ung), len(gseq))
        if sum(a == b for a, b in zip(ung[:n], gseq[:n])) / max(1, n) > 0.99 and abs(len(ung) - len(gseq)) < 50: return a0, cand[1], cds
    return None
def build_colinfo(arow, cds):
    ref2col, k = {}, 0
    for c, ch in enumerate(arow):
        if ch != "-": k += 1; ref2col[k] = c
    info = {}
    for cd in cds:
        pos, rev = cds_positions(cd["loc"])
        for j in range(len(pos) // 3):
            ps = pos[3 * j:3 * j + 3]
            if any(p not in ref2col for p in ps): continue
            cols = [ref2col[p] for p in ps]
            for ph in range(3): info.setdefault(cols[ph], (cols, ph, rev))
    return info
def alt_class(cons, cols, ph, rev, a):
    b = [int(cons[c]) for c in cols]
    if rev: b = [3 - x for x in b]; a = 3 - a
    x = CT["".join("ACGT"[i] for i in b)]; mt = b[:]; mt[ph] = a; y = CT["".join("ACGT"[i] for i in mt)]
    return "stop" if (y == "*" and x != "*") else ("syn" if x == y else "nonsyn")
FOLD = ["dens10","dens30","dens100","log_dist_poly","gc50","rel_pos","cov_pre","is_top_phase","rel_phase","base_A","base_C","base_G","base_T"]
FANN = ["coding","cp1","cp2","cp3","syn_frac","ts_syn","tv_syn","stop_frac"]
FEATS = FOLD + FANN
XS, YS, VS, NS = [], [], [], []
