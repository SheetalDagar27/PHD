#!/usr/bin/env python3
# Step 2. Multiple sequence alignment of each virus with MAFFT (--auto).
# Input : 01_filtered_fasta/<virus>.fasta
# Output: 02_aligned_fasta/<virus>.fasta
import os, json, subprocess

NAMES = json.load(open("virus_names.json"))
os.makedirs("02_aligned_fasta", exist_ok=True)

for i, virus in enumerate(sorted(NAMES.keys()), 1):
    inp = os.path.join("01_filtered_fasta", virus + ".fasta")
    out = os.path.join("02_aligned_fasta",  virus + ".fasta")

    if not os.path.exists(inp):
        continue

    if os.path.exists(out):
        n_out = sum(1 for l in open(out) if l.startswith(">"))
        if n_out > 0:
            print(f"[SKIP] {virus}", flush=True)
            continue

    n = sum(1 for l in open(inp) if l.startswith(">"))
    cmd = ["mafft", "--auto", "--thread", "-1", inp]

    print(f"[{i}/42] {virus} | {n} seqs | auto", flush=True)

    with open(out, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE)

    if result.returncode == 0:
        print(f"  done", flush=True)
    else:
        print(f"  ERROR: {result.stderr.decode()[:150]}", flush=True)

print("ALL DONE", flush=True)
