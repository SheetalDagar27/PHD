#!/usr/bin/env python3
# Helper functions: fasta reading, GenBank download and parsing, CDS coordinates, codon table.
# GenBank files are cached in 09_annot/genbank.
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
