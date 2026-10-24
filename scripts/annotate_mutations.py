#!/usr/bin/env python3
# Step 10. Classifies every McAN mutation as synonymous, non-synonymous, stop, non-coding or indel using the
#   GenBank CDS of a reference.
# Input : 02_aligned_fasta/<virus>.fasta, 05_mcan_networks/<virus>/Hap_out.tsv, GenBank records
# Output: 09_annot/mutation_classes.tsv
import os, re, sys, time, csv, urllib.request, numpy as np
from collections import defaultdict, Counter
R = os.environ.get("PHDROOT", os.path.expanduser("~/PHD")); ALN = f"{R}/02_aligned_fasta"; NET = f"{R}/05_mcan_networks"
GB = f"{R}/09_annot/genbank"; os.makedirs(GB, exist_ok=True)
MUT = re.compile(r"(\d+)\((\w+):([^>]*)->([^)]*)\)")
CT = {}
B = "TCAG"; AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
for i, a in enumerate(AA): CT[B[i // 16] + B[(i // 4) % 4] + B[i % 4]] = a
def read_fa(p):
    recs, name, buf = [], None, []
    for line in open(p):
        if line.startswith(">"):
            if name is not None: recs.append((name, "".join(buf).upper()))
            name, buf = line[1:].strip(), []
        else: buf.append(line.strip())
    if name is not None: recs.append((name, "".join(buf).upper()))
    return recs
def fetch(acc):
    out = f"{GB}/{acc}.gb"
    if os.path.exists(out) and os.path.getsize(out) > 500: return out
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id={acc}&rettype=gb&retmode=text"
    open(out, "w").write(urllib.request.urlopen(url, timeout=60).read().decode()); time.sleep(0.5)
    return out
def parse_gb(p):
    txt = open(p).read().split("\n"); cds, seq, mode, cur = [], [], None, None
    for line in txt:
        if line.startswith("FEATURES"): mode = "F"; continue
        if line.startswith("ORIGIN"): mode = "S"; continue
        if line.startswith("//"): break
        if mode == "S": seq.append(re.sub(r"[^a-zA-Z]", "", line)); continue
        if mode == "F":
            if re.match(r"^ {5}\S", line):
                cur = None
                if re.match(r"^ {5}CDS\s", line): cur = dict(loc=line[21:].strip(), name="", inloc=True); cds.append(cur)
            elif cur is not None:
                s = line.strip()
                if s.startswith("/"):
                    cur["inloc"] = False
                    m = re.match(r'/(gene|product)="?([^"]*)', s)
                    if m and (m.group(1) == "gene" or not cur["name"]) : cur["name"] = m.group(2) if m.group(1) == "gene" or not cur["name"] else cur["name"]
                elif cur["inloc"]: cur["loc"] += s
    return cds, "".join(seq).upper()
def cds_positions(loc):
    parts = [(int(a), int(b)) for a, b in re.findall(r"(\d+)\.\.>?(\d+)", loc.replace("<", ""))]
    if not parts: parts = [(int(a), int(a)) for a in re.findall(r"\b(\d+)\b", loc)]
    pos = [p for a, b in parts for p in range(a, b + 1)]
    return pos[::-1] if "complement" in loc else pos, ("complement" in loc)
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}
sites, muts_out, summary = [], [], []
for f in sorted(os.listdir(ALN)):
    if not f.endswith(".fasta"): continue
    v = f[:-6]; recs = read_fa(f"{ALN}/{f}")
    nc = next((r for r in recs if r[0].startswith("NC_")), None)
    if nc is None: print("NO NC_", v); continue
    cands = [nc] + sorted([r for r in recs if r is not nc and re.match(r"^[A-Z]{1,2}_?\d+", r[0])], key=lambda r: -len(r[1].replace("-", "")))[:12]
    acc = None
    for cand in cands:
        a0 = re.split(r"[\s|]", cand[0])[0]
        try: gbp = fetch(a0)
        except Exception as e: continue
        cds, gseq = parse_gb(gbp)
        if not cds: continue
        arow = cand[1]; ung0 = arow.replace("-", ""); n0 = min(len(ung0), len(gseq))
        if sum(a == b for a, b in zip(ung0[:n0], gseq[:n0])) / max(1, n0) > 0.99 and abs(len(ung0) - len(gseq)) < 50: acc = a0; break
    if acc is None: print("NO ANNOTATED REF", v); continue
    col2ref, k = {}, 0
    for c, ch in enumerate(arow, 1):
        if ch != "-": k += 1; col2ref[c] = k
    ung = arow.replace("-", ""); n = min(len(ung), len(gseq))
    ident = sum(a == b for a, b in zip(ung[:n], gseq[:n])) / max(1, n)
    refpos = {}
    for ci, c in enumerate(cds):
        pos, rev = cds_positions(c["loc"])
        for idx, p in enumerate(pos): refpos.setdefault(p, []).append((ci, idx, rev))
    cp = {ci: cds_positions(c["loc"])[0] for ci, c in enumerate(cds)}
    def classify(col, alt):
        r = col2ref.get(col)
        if r is None: return "unmapped", "", 0
        if r not in refpos: return "noncoding", "", 0
        res = []
        for ci, idx, rev in refpos[r]:
            cod = idx // 3; ph = idx % 3; ps = cp[ci][cod * 3: cod * 3 + 3]
            if len(ps) < 3: continue
            cb = [gseq[p - 1] for p in ps]
            if rev: cb = [COMP.get(x, "N") for x in cb]; a2 = COMP.get(alt, "N")
            else: a2 = alt
            if "N" in cb or a2 not in "ACGT" or any(x not in "ACGT" for x in cb): continue
            mt = cb[:]; mt[ph] = a2
            if mt[ph] == cb[ph]: res.append(("same", cds[ci]["name"], ph + 1)); continue
            x, y = CT["".join(cb)], CT["".join(mt)]
            res.append(("stop" if y == "*" and x != "*" else ("syn" if x == y else "nonsyn"), cds[ci]["name"], ph + 1))
        if not res: return "noncoding", "", 0
        for want in ("stop", "nonsyn", "syn", "same"):
            for cl, nm, ph in res:
                if cl == want: return cl, nm, ph
    cnt = Counter(); chk = Counter(); miss = Counter(); aln_cols = {}
    for line in open(f"{NET}/{v}/Hap_out.tsv"):
        t = line.rstrip("\n").split("\t"); raw = t[2] if len(t) > 2 else ""
        for m in MUT.findall(raw):
            pos, typ, ref, alt = int(m[0]), m[1], m[2], m[3]
            key = (pos, typ, alt)
            if key in aln_cols: continue
            if typ == "SNP" and len(alt) == 1:
                cl, nm, ph = classify(pos, alt.upper())
                ok = any(r[1][pos - 1:pos] == alt.upper() for r in recs if len(r[1]) >= pos)
                chk["alt_found" if ok else "alt_missing"] += 1
                if not ok: miss[alt.upper()] += 1
            else: cl, nm, ph = "indel", "", 0
            aln_cols[key] = 1; cnt[cl] += 1
            muts_out.append((v, pos, typ, ref, alt, cl, nm, ph))
    tot = sum(cnt.values())
    summary.append((v, acc, len(cds), f"{ident:.3f}", tot, cnt["syn"], cnt["nonsyn"], cnt["stop"], cnt["noncoding"], cnt["indel"], cnt["same"], f"{chk['alt_found']}/{chk['alt_found']+chk['alt_missing']}"))
    print(f"{v[:40]:40s} {acc} cds={len(cds):2d} seqmatch={ident:.3f} muts={tot:5d} syn={cnt['syn']:4d} nonsyn={cnt['nonsyn']:4d} stop={cnt['stop']:3d} noncod={cnt['noncoding']:4d} unmapped={cnt['unmapped']:4d} indel={cnt['indel']:3d} same={cnt['same']:3d} altcheck={chk['alt_found']}/{chk['alt_found']+chk['alt_missing']} refacc={acc} missalt={dict(miss.most_common(3))}", flush=True)
with open(f"{R}/09_annot/mutation_classes.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["virus", "aln_col", "type", "ref", "alt", "class", "gene", "codon_pos"]); w.writerows(muts_out)
print("saved", len(muts_out))
