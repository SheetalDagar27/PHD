#!/usr/bin/env python3
"""Step 11 of the pipeline: per-virus recombination detection on the alignments.

The existing recomb_screen.py is a Phi-type SCREEN: it says whether an alignment carries a
recombination signal, but it does not say which sequences are recombinant. This step runs a
published breakpoint-level method so that individual recombinant sequences can be named,
listed and (optionally) excluded in a sensitivity analysis of the site model.

Engines
  3seq     3SEQ (Lam, Ratmann and Boni 2018). Fast enough for several hundred sequences.
  openrdp  OpenRDP, the Python re-implementation of RDP, which also bundles 3Seq and GENECONV.

Inputs   <root>/02_aligned_fasta/<virus>.fasta          (output of run_mafft.py)
Outputs  <root>/11_recomb/<virus>/                      raw engine output, one folder per virus
         <root>/11_recomb/exclude/<virus>.txt           accessions called recombinant, one per line
         <root>/11_recomb/recomb_summary.tsv            one row per virus
         <root>/logs/recomb_detect.log                  when run with nohup

One-time setup for 3SEQ (run `3seq -h` to check the flags for the installed version):
    git clone https://gitlab.com/lamhm/3seq.git && cd 3seq && make
    ./3seq -gen-p PVT.3SEQ.2017.700 700   # build the p-value table once (about 437 MB)
    sudo cp 3seq /usr/local/bin/          # or pass --threeseq /path/to/3seq
The table is passed explicitly to every run with -ptable (see --ptable).

Usage
    python3 recomb_detect.py --selftest                 # check the parser, no engine needed
    python3 recomb_detect.py                            # all viruses, 3SEQ
    python3 recomb_detect.py --engine openrdp
    python3 recomb_detect.py --viruses "Potato virus Y,Plum pox virus" --force

Nothing outside <root>/11_recomb is written. Viruses already finished are skipped unless --force.
"""
import os, re, csv, sys, glob, shlex, argparse, subprocess, tempfile

R = os.environ.get("PHDROOT", os.path.expanduser("~/PHD"))
ap = argparse.ArgumentParser(description="Per-virus recombination detection (pipeline step 11).")
ap.add_argument("--aln", default=f"{R}/02_aligned_fasta", help="folder of aligned FASTA files")
ap.add_argument("--out", default=f"{R}/11_recomb", help="output folder")
ap.add_argument("--engine", default="3seq", choices=["3seq", "openrdp"])
ap.add_argument("--threeseq", default=os.environ.get("THREESEQ", "3seq"), help="path to the 3seq binary")
ap.add_argument("--ptable", default=os.environ.get("THREESEQ_PTABLE", os.path.expanduser("~/PHD/3seq/PVT.3SEQ.2017.700")),
                help="3SEQ p-value table file (built once with: 3seq -gen-p PVT.3SEQ.2017.700 700)")
ap.add_argument("--openrdp", default=os.environ.get("OPENRDP", "openrdp"), help="path to the openrdp executable")
ap.add_argument("--methods", default="3seq,geneconv,maxchi,chimaera,rdp",
                help="openrdp only: methods to run (bootscan and siscan are slow on large alignments)")
ap.add_argument("--alpha", type=float, default=0.05, help="significance threshold on the corrected p-value")
ap.add_argument("--mincov", type=float, default=0.5, help="drop sequences with less than this fraction of non-gap columns")
ap.add_argument("--maxseq", type=int, default=400, help="cap on sequences per virus; 0 disables the cap")
ap.add_argument("--viruses", default="", help="comma-separated subset; default is every alignment found")
ap.add_argument("--timeout", type=int, default=7200, help="seconds allowed per virus")
ap.add_argument("--force", action="store_true", help="recompute viruses that already have output")
ap.add_argument("--selftest", action="store_true", help="parse a synthetic result file and exit")
args = ap.parse_args()

ACC = re.compile(r"[^A-Za-z0-9_.-]")


def read_fa(path):
    """Minimal FASTA reader; returns a list of (header, sequence)."""
    recs, name, buf = [], None, []
    for line in open(path):
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(buf)))
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name is not None:
        recs.append((name, "".join(buf)))
    return recs


def accession(header):
    """First token of a FASTA header, version suffix removed, matching base() in site_lib."""
    return ACC.sub("_", re.split(r"[|]", header.split()[0])[0]).split(".")[0]


def prepare(recs, mincov, maxseq):
    """Rename to accession only, drop poorly covered and duplicate-named sequences, cap the count.

    Returns (kept records, number dropped for coverage). Sequences are kept in file order so that
    the cap takes an arbitrary but reproducible subset rather than a date-biased one.
    """
    out, seen, low = [], set(), 0
    for h, s in recs:
        cov = 1.0 - (s.count("-") + s.count(".")) / max(len(s), 1)
        if cov < mincov:
            low += 1
            continue
        a = accession(h)
        if a in seen:
            continue
        seen.add(a)
        out.append((a, s.upper()))
    if maxseq and len(out) > maxseq:
        step = len(out) / maxseq
        out = [out[int(i * step)] for i in range(maxseq)]
    return out, low


def write_fa(recs, path):
    with open(path, "w") as f:
        for a, s in recs:
            f.write(f">{a}\n")
            for i in range(0, len(s), 60):
                f.write(s[i:i + 60] + "\n")


def norm(h):
    return re.sub(r"[^a-z]", "", h.lower())


def parse_3seq(path, alpha):
    """Read a 3SEQ <id>.3s.rec.csv table.

    The delimiter (tab or comma) is detected, and columns are located by name because their order and
    spelling have changed between 3SEQ versions. The child (recombinant) column is the one named like
    C_ACCNUM or Child. Significance uses the Dunn-Sidak corrected p-value (DS(p)) when present and the
    uncorrected p otherwise; the returned flag says which was used.
    """
    text = open(path).read()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [], None, 0
    delim = "\t" if lines[0].count("\t") >= lines[0].count(",") else ","
    rows = list(csv.reader(lines, delimiter=delim))
    head = [norm(c) for c in rows[0]]
    ci = next((i for i, h in enumerate(head) if "caccnum" in h or h == "cname" or h.startswith("child") or h.startswith("cseq")), None)
    pi = max((i for i, h in enumerate(head) if h.startswith("dsp")), default=None)   # last DS(p) column has full precision
    corrected = pi is not None
    if pi is None:
        pi = next((i for i, h in enumerate(head) if h == "p" or h.startswith("pvalue") or h.startswith("puncorr")), None)
    if ci is None or pi is None:
        raise ValueError(f"unrecognised header in {path}: {rows[0][:10]}")
    sig = []
    for r in rows[1:]:
        if len(r) <= max(ci, pi):
            continue
        try:
            p = float(r[pi])
        except ValueError:
            continue
        if p < alpha:
            sig.append((r[ci].strip().split(".")[0], p))
    return sig, corrected, len(rows) - 1


def parse_openrdp(path, alpha):
    """Read an OpenRDP CSV. Columns are matched by name; the recombinant sequence column is used."""
    rows = list(csv.reader(open(path)))
    rows = [r for r in rows if r and any(c.strip() for c in r)]
    if not rows:
        return [], False, 0
    head = [norm(c) for c in rows[0]]
    ci = next((i for i, h in enumerate(head) if "recombinant" in h), None)
    pi = next((i for i, h in enumerate(head) if "pvalue" in h or h == "p"), None)
    if ci is None or pi is None:
        raise ValueError(f"unexpected header in {path}: {rows[0][:8]}")
    sig = []
    for r in rows[1:]:
        if len(r) <= max(ci, pi):
            continue
        try:
            p = float(r[pi])
        except ValueError:
            continue
        if p < alpha:
            sig.append((r[ci].split(".")[0], p))
    return sig, False, len(rows) - 1


def selftest():
    """Parse one synthetic file per engine and check the recombinant set and p-value handling."""
    d = tempfile.mkdtemp()
    rec = os.path.join(d, "t.3s.rec")
    with open(rec, "w") as f:
        f.write("P_ACCNUM\tQ_ACCNUM\tC_ACCNUM\tm\tn\tk\tp\tHS?\tlog(p)\tDS(p)\tDS(p)_threshold\n")
        f.write("AB000001\tAB000002\tAB000003.1\t10\t20\t5\t1e-9\tyes\t-20.7\t1e-6\t0.05\n")
        f.write("AB000001\tAB000004\tAB000005.2\t10\t20\t5\t1e-3\tno\t-6.9\t0.9\t0.05\n")
        f.write("AB000002\tAB000004\tAB000003.1\t10\t20\t5\t1e-8\tyes\t-18.4\t1e-5\t0.05\n")
    sig, corr, n = parse_3seq(rec, 0.05)
    assert corr is True, "the DS(p) column should have been found"
    assert n == 3, n
    assert sorted({a for a, _ in sig}) == ["AB000003"], sig
    recc = os.path.join(d, "t2.3s.rec.csv")      # same content, comma-delimited, different header spelling
    with open(recc, "w") as f:
        f.write("Parent,Q,Child,m,n,k,p,HS?,log(p),DS(p),min_rec_length\n")
        f.write("A,B,AB000003.1,10,20,5,1e-9,yes,-20.7,1e-6,300\n")
        f.write("A,B,AB000005.1,10,20,5,1e-3,no,-6.9,0.9,300\n")
    sigc, corrc, nc = parse_3seq(recc, 0.05)
    assert corrc is True and nc == 2 and [a for a, _ in sigc] == ["AB000003"], (sigc, corrc, nc)
    csvp = os.path.join(d, "t.csv")
    with open(csvp, "w") as f:
        f.write("Method,StartLocation,EndLocation,Recombinant,Parent1,Parent2,Pvalue\n")
        f.write("MaxChi,100,400,XY000001.1,A,B,0.0001\n")
        f.write("RDP,100,400,XY000002.1,A,B,0.40\n")
    sig2, corr2, n2 = parse_openrdp(csvp, 0.05)
    assert corr2 is False and n2 == 2, (corr2, n2)
    assert [a for a, _ in sig2] == ["XY000001"], sig2
    recs = [("AB1.1 virus x", "ACGT" * 10), ("AB1.1 duplicate", "ACGT" * 10),
            ("AB2.1 short", "-" * 35 + "ACGTA"), ("AB3.1 ok", "ACGT" * 10)]
    kept, low = prepare(recs, 0.5, 0)
    assert [a for a, _ in kept] == ["AB1", "AB3"], kept
    assert low == 1, low
    kept2, _ = prepare([(f"X{i}.1", "ACGT") for i in range(10)], 0.0, 4)
    assert len(kept2) == 4, kept2
    print("self-test passed: 3SEQ parser, OpenRDP parser, coverage filter, de-duplication, sequence cap")


if args.selftest:
    selftest()
    sys.exit()

os.makedirs(f"{args.out}/exclude", exist_ok=True)
wanted = [v.strip() for v in args.viruses.split(",") if v.strip()]
files = sorted(glob.glob(f"{args.aln}/*.fasta"))
if wanted:
    files = [f for f in files if os.path.basename(f)[:-6] in wanted]
if not files:
    sys.exit(f"no alignments found in {args.aln}")

summary, failed = [], []
for fp in files:
    v = os.path.basename(fp)[:-6]
    vd = f"{args.out}/{v}"
    os.makedirs(vd, exist_ok=True)
    vid = re.sub(r"[^A-Za-z0-9_.-]", "_", v)          # run identifier without spaces
    res = f"{vd}/{vid}.3s.rec.csv" if args.engine == "3seq" else f"{vd}/{vid}.openrdp.csv"
    recs = read_fa(fp)
    kept, low = prepare(recs, args.mincov, args.maxseq)
    if len(kept) < 12:
        print(f"{v:52s} skipped, only {len(kept)} usable sequences", flush=True)
        summary.append([v, len(recs), len(kept), "", "", "", "", "too few sequences"])
        continue
    if os.path.exists(res) and not args.force:
        print(f"{v:52s} already done, reusing {os.path.basename(res)}", flush=True)
    else:
        clean = os.path.abspath(f"{vd}/{vid}.clean.fasta")
        write_fa(kept, clean)
        if args.engine == "3seq":
            cmd = [args.threeseq, "-full", clean, "-ptable", args.ptable, "-id", vid]
        else:
            cmd = [args.openrdp, clean, "-o", res] + sum([["-m", m] for m in args.methods.split(",") if m], [])
        print(f"{v:52s} n={len(kept)} running: {shlex.join(cmd)}", flush=True)
        try:
            # 3SEQ asks Y/N before loading the 437 MB table; "Y" on stdin answers it non-interactively.
            p = subprocess.run(cmd, input="Y\n" * 5, capture_output=True, text=True, timeout=args.timeout, cwd=vd)
        except FileNotFoundError:
            sys.exit(f"{cmd[0]} not found. Install it, or pass --threeseq / --openrdp with the full path.")
        except subprocess.TimeoutExpired:
            print(f"{v:52s} TIMEOUT after {args.timeout}s", flush=True)
            summary.append([v, len(recs), len(kept), "", "", "", "", "timeout"])
            failed.append(v)
            continue
        open(f"{vd}/{vid}.engine.log", "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
        if not os.path.exists(res):
            tail = (p.stderr or p.stdout).strip().splitlines()[-3:]
            print(f"{v:52s} FAILED, no result file. Last output: {' | '.join(tail)}", flush=True)
            summary.append([v, len(recs), len(kept), "", "", "", "", "engine failed"])
            failed.append(v)
            continue
    try:
        sig, corrected, ntested = (parse_3seq if args.engine == "3seq" else parse_openrdp)(res, args.alpha)
    except ValueError as e:
        print(f"{v:52s} PARSE ERROR: {e}", flush=True)
        summary.append([v, len(recs), len(kept), "", "", "", "", "parse error"])
        failed.append(v)
        continue
    children = sorted({a for a, _ in sig})
    minp = min([p for _, p in sig], default="")
    open(f"{args.out}/exclude/{v}.txt", "w").write("\n".join(children) + ("\n" if children else ""))
    print(f"{v:52s} sequences={len(kept):4d} (dropped {low} low-coverage) events={ntested:6d} "
          f"significant={len(sig):5d} recombinant_sequences={len(children):4d} "
          f"({len(children) / len(kept):.1%}){'' if corrected else '  [uncorrected p]'}", flush=True)
    summary.append([v, len(recs), len(kept), ntested, len(sig), len(children),
                    round(len(children) / len(kept), 4), "corrected" if corrected else "uncorrected p"])

with open(f"{args.out}/recomb_summary.tsv", "w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["virus", "n_sequences", "n_used", "n_events_reported", "n_significant",
                "n_recombinant_sequences", "frac_recombinant", "note"])
    w.writerows(summary)
done = [s for s in summary if s[5] != ""]
tot = sum(s[5] for s in done)
print(f"\n{len(done)} of {len(files)} viruses analysed; {tot} recombinant sequences in total")
print(f"summary: {args.out}/recomb_summary.tsv")
print(f"exclusion lists: {args.out}/exclude/<virus>.txt")
if failed:
    print(f"not analysed ({len(failed)}): {', '.join(failed)}")
