#!/usr/bin/env python3
# Step 4. Builds the haplotype network of each virus with McAN (siteMask first, then network).
# Input : 03_snp_results/<virus>.vcf, 04_metadata/<virus>.tsv
# Output: 05_mcan_networks/<virus>/Hap_out.tsv, sitemask.txt, Edges_out.tsv
import os, json, subprocess

NAMES = json.load(open("virus_names.json"))
MCAN  = "/home/adminsheetal27/agri_imp/current/McAN/build/McAN"
VCF   = "03_snp_results"
META  = "04_metadata"
OUT   = "05_mcan_networks"
os.makedirs(OUT, exist_ok=True)

print(f"\n{'#':<4} {'Virus':<52} {'Haps':>6}  Status")
print("=" * 72)

for i, virus in enumerate(sorted(NAMES.keys()), 1):
    vcf_file  = os.path.join(VCF,  virus + ".vcf")
    meta_file = os.path.join(META, virus + ".tsv")
    vdir      = os.path.join(OUT,  virus)
    mask_file = os.path.join(vdir, "sitemask.txt")
    net_tsv   = os.path.join(vdir, "network.tsv")

    if not os.path.exists(vcf_file):
        print(f"{i:<4} {virus:<52} MISSING VCF"); continue
    if not os.path.exists(meta_file):
        print(f"{i:<4} {virus:<52} MISSING META"); continue

    if os.path.exists(net_tsv):
        haps = sum(1 for l in open(net_tsv) if not l.startswith("#") and l.strip())
        print(f"{i:<4} {virus:<52} {haps:>6}  [SKIP]"); continue

    os.makedirs(vdir, exist_ok=True)

    # siteMask
    r1 = subprocess.run([
        MCAN, "siteMask",
        "-f", vcf_file,
        "-m", meta_file,
        "-q", "0.001",
        "-o", mask_file
    ], capture_output=True)

    if r1.returncode != 0:
        print(f"{i:<4} {virus:<52} siteMask ERROR: {r1.stderr.decode()[:100]}"); continue

    # network
    cmd2 = [
        MCAN,
        "-f", vcf_file,
        "-m", meta_file,
        "-o", vdir,
        "-T"
    ]
    if os.path.exists(mask_file):
        cmd2 += ["-s", mask_file]

    r2 = subprocess.run(cmd2, capture_output=True)

    if r2.returncode != 0:
        print(f"{i:<4} {virus:<52} network ERROR: {r2.stderr.decode()[:100]}"); continue

    # locate the output tsv
    tsv = None
    for f in os.listdir(vdir):
        if f.endswith(".tsv"):
            tsv = os.path.join(vdir, f); break

    if tsv:
        haps = sum(1 for l in open(tsv) if not l.startswith("#") and l.strip())
        print(f"{i:<4} {virus:<52} {haps:>6}  done")
    else:
        print(f"{i:<4} {virus:<52} no TSV produced")

print("\nALL DONE")
