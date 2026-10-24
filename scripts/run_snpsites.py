#!/usr/bin/env python3
# Step 3. Extracts variable sites from each alignment with snp-sites (VCF output).
# Input : 02_aligned_fasta/<virus>.fasta
# Output: 03_snp_results/<virus>.vcf
import os, json, subprocess

NAMES = json.load(open("virus_names.json"))
os.makedirs("03_snp_results", exist_ok=True)

print(f"\n{'#':<4} {'Full Virus Name':<52} {'SNPs':>8}  Status")
print("=" * 75)

for i, virus in enumerate(sorted(NAMES.keys()), 1):
    inp = os.path.join("02_aligned_fasta", virus + ".fasta")
    out = os.path.join("03_snp_results",   virus + ".vcf")

    if not os.path.exists(inp):
        print(f"{i:<4} {virus:<52} MISSING INPUT")
        continue

    result = subprocess.run(
        ["snp-sites", "-v", "-o", out, inp],
        capture_output=True
    )

    if result.returncode == 0:
        snps = sum(1 for l in open(out) if not l.startswith("#"))
        print(f"{i:<4} {virus:<52} {snps:>8}  done")
    else:
        print(f"{i:<4} {virus:<52} ERROR: {result.stderr.decode()[:80]}")

print("\nDone — VCF files in 03_snp_results/")
