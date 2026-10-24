#!/usr/bin/env python3
# Step 6. Adds the accession-based label to the haplotype features (older records = 0, recent records = 1).
# Input : 06_features/all_features.csv, 05_mcan_networks/*/Hap_out.tsv
# Output: 06_features/labeled_features_v2.csv (columns acc_score, acc_label, acc_label_strict)
import os, re, csv
from collections import Counter
ROOT = os.path.expanduser("~/PHD"); NET = f"{ROOT}/05_mcan_networks"
FEAT = f"{ROOT}/06_features/all_features.csv"; OUT = f"{ROOT}/06_features/labeled_features_v2.csv"
OLD = "NC AF AJ AY AB AX AM AP DQ EF EU FJ FM FN FR GQ GU HE HF HG HM HQ JF JN JQ JX KC KF KJ KM KP KR KT KU KX KY LN LK LR".split()
MID = "MF MG MH MK MN MT LC".split()
NEW = "MW MZ OK OL OM ON OP OQ OR OS OT OU OV OW OX OY OZ PP PQ PR PS PT PU PV PW PX PY PZ".split()
SCORE = {**{p: 0.0 for p in OLD}, **{p: 0.5 for p in MID}, **{p: 1.0 for p in NEW}}
WSMV_REF = {a.split(".")[0] for a in ["AF057533","NC_001886.1","AF285170.1","AF285169.1","EU914917.1","AF454454.1","AF454455.1","AF511615.2","AF511614.2","AF511643.2","AF511630.2","AF511618.2","AF511619.2","FJ348358.1","FJ348359.1"]}
unknown = Counter()
def prefix(acc):
    a = acc.split(".")[0].strip().upper()
    if a.startswith("NC_"): return "NC"
    m = re.match(r"[A-Z]+", a)
    if not m: return "XX"
    return "OLD1" if len(m.group(0)) == 1 else m.group(0)[:2]
def sc(acc):
    p = prefix(acc)
    if p == "OLD1": return 0.0
    if p not in SCORE: unknown[p] += 1
    return SCORE.get(p, 0.5)
def label(virus, accs):
    if virus == "Tomato brown rugose fruit virus": return 1.0, 1, 1
    if virus == "Wheat streak mosaic virus" and any(a.split(".")[0] in WSMV_REF for a in accs): return 0.0, 0, 0
    s = [sc(a) for a in accs]; raw = sum(s) / len(s) if s else 0.0
    adj = raw * 0.6 if len(accs) > 15 else raw
    strict = 0 if raw <= 0.25 else (1 if raw >= 0.75 else "")
    return raw, (1 if adj >= 0.5 else 0), strict
lab = {}
for v in sorted(os.listdir(NET)):
    p = f"{NET}/{v}/Hap_out.tsv"
    if not os.path.exists(p): continue
    for line in open(p):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 2: lab[(v, int(t[0].split("_")[1]))] = label(v, [a for a in t[1].split(";") if a])
rows = list(csv.DictReader(open(FEAT)))
fn = list(rows[0].keys()) + ["acc_score", "acc_label", "acc_label_strict"]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fn); w.writeheader()
    for r in rows:
        raw, l, s = lab[(r["virus"], int(r["node"]))]
        r.update(acc_score=f"{raw:.3f}", acc_label=l, acc_label_strict=s); w.writerow(r)
c1 = Counter(str(lab[k][1]) for k in lab); c2 = Counter(str(lab[k][2]) for k in lab)
print("acc_label        :", dict(c1)); print("acc_label_strict :", dict(c2), "('' = borderline, dropped)")
print("unknown prefixes (scored 0.5):", dict(unknown.most_common(15)))
print("->", OUT)
