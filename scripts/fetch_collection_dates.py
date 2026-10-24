#!/usr/bin/env python3
# Step 1b. Date correction. Reads the GenBank collection_date of every accession listed in 04_metadata.
# Input : 04_metadata/*.tsv
# Output: collection_dates.tsv (status COLLECTION = real collection date, NONE = no collection date in the record)
# Usage : python3 fetch_collection_dates.py ~/PHD/04_metadata collection_dates.tsv
import sys, glob, os, re, time, urllib.request, urllib.parse

MON = {m: i for i, m in enumerate(
    ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"], 1)}

def to_iso(raw):
    r = raw.strip()
    m = re.fullmatch(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", r)
    if m: return f"{m[3]}-{MON[m[2].lower()]:02d}-{int(m[1]):02d}"
    m = re.fullmatch(r"([A-Za-z]{3})-(\d{4})", r)
    if m: return f"{m[2]}-{MON[m[1].lower()]:02d}"
    m = re.fullmatch(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", r)
    if m: return "-".join(x for x in (m[1], m[2], m[3]) if x)
    return ""          # ranges, "missing", free text -> treat as unusable

def parse(gb_text):
    out = {}
    for rec in gb_text.split("\n//"):
        v = re.search(r"^VERSION\s+(\S+)", rec, re.M)
        if not v: continue
        c = re.search(r'/collection_date="([^"]*)"', rec)
        out[v.group(1)] = c.group(1) if c else ""
    return out

def fetch(ids):
    data = urllib.parse.urlencode({"db": "nuccore", "id": ",".join(ids),
                                   "rettype": "gb", "retmode": "text"}).encode()
    for attempt in range(5):
        try:
            with urllib.request.urlopen(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", data, timeout=120) as r:
                return r.read().decode()
        except Exception as e:
            print("  retry", attempt + 1, e, file=sys.stderr); time.sleep(3 * (attempt + 1))
    raise SystemExit("NCBI fetch failed repeatedly - rerun later")

def main(meta_dir, out_file):
    rows = []          # (virus, acc, old_date)
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(meta_dir), "*.tsv"))):
        virus = os.path.basename(f)[:-4]
        if virus.startswith(("Hap_out", "Edges_out")): continue
        for line in open(f):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4: rows.append((virus, p[1], p[2]))
    accs = sorted({a for _, a, _ in rows})
    print(len(rows), "rows,", len(accs), "unique accessions", file=sys.stderr)
    got = {}
    for i in range(0, len(accs), 100):
        got.update(parse(fetch(accs[i:i + 100])))
        print(f"  fetched {min(i+100, len(accs))}/{len(accs)}", file=sys.stderr)
        time.sleep(0.5)          # NCBI limit: 3 requests/s without an API key
    with open(out_file, "w") as o:
        o.write("virus\taccession\told_date\tcollection_date_raw\tcollection_date_iso\tstatus\n")
        for virus, acc, old in rows:
            raw = got.get(acc)
            if raw is None:   status, raw, iso = "NOT_FETCHED", "", ""
            elif raw == "":   status, iso = "NONE", ""
            else:
                iso = to_iso(raw); status = "COLLECTION" if iso else "UNUSABLE"
            o.write(f"{virus}\t{acc}\t{old}\t{raw}\t{iso}\t{status}\n")
    from collections import Counter
    print(Counter(s for s in (l.rstrip().split("\t")[-1] for l in open(out_file).readlines()[1:])),
          file=sys.stderr)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
