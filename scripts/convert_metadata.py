#!/usr/bin/env python3
# Step 1. Converts the NCBI metadata csv of each virus (meta data ncbi/<virus>.csv) into the 6-column tab file
#   used by McAN.
# Input : meta data ncbi/<virus>.csv
# Output: 04_metadata/<virus>.tsv   (columns: *, accession, date, country, *, *)
import os, json, csv

NAMES = json.load(open("virus_names.json"))
META_DIR = "meta data ncbi"
OUT_DIR  = "04_metadata"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"\n{'#':<4} {'Virus':<52} {'Seqs':>6}  {'WithDate':>9}  Status")
print("=" * 78)

for i, virus in enumerate(sorted(NAMES.keys()), 1):
    csv_path = os.path.join(META_DIR, virus + ".csv")
    out_path = os.path.join(OUT_DIR,  virus + ".tsv")

    if not os.path.exists(csv_path):
        print(f"{i:<4} {virus:<52} MISSING CSV"); continue

    rows = []
    with_date = 0

    with open(csv_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            acc = row.get("Accession","").strip()
            if not acc: continue

            # Country
            country = (row.get("Geo_Location","") or row.get("Country","") or "Unknown").strip()
            country = country.split(":")[0].strip()
            if not country: country = "Unknown"

            # date: Collection_Date if present, otherwise Release_Date
            date = ""
            for col in ["Collection_Date", "Release_Date"]:
                val = row.get(col, "").strip()
                if not val: continue
                # YYYY-MM-DD
                if len(val) >= 10 and val[4] == "-":
                    date = val[:10]
                    with_date += 1
                    break
                # YYYY-MM
                elif len(val) == 7 and val[4] == "-":
                    date = val
                    with_date += 1
                    break
                # YYYY
                elif len(val) >= 4 and val[:4].isdigit():
                    date = val[:4]
                    with_date += 1
                    break

            if not date:
                date = "Unknown"

            rows.append((acc, date, country))

    # McAN format: * accession date country * *
    with open(out_path, "w") as f:
        for acc, date, country in rows:
            f.write(f"*\t{acc}\t{date}\t{country}\t*\t*\n")

    print(f"{i:<4} {virus:<52} {len(rows):>6}  {with_date:>9}  done")

print("\nALL DONE")
