#!/usr/bin/env python3
# One-time patch applied to annotate_mutations.py (reference choice and unmapped-column counts). Kept for the
#   record.
import sys
p = sys.argv[1]; s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:50]
    s = s.replace(old, new)
rep('''    acc = re.split(r"[\\s|]", nc[0])[0]
    try: gbp = fetch(acc)
    except Exception as e: print("FETCH FAIL", v, acc, e); continue
    cds, gseq = parse_gb(gbp); arow = nc[1]
''', '''    cands = [nc] + sorted([r for r in recs if r is not nc and re.match(r"^[A-Z]{1,2}_?\\d+", r[0])], key=lambda r: -len(r[1].replace("-", "")))[:12]
    acc = None
    for cand in cands:
        a0 = re.split(r"[\\s|]", cand[0])[0]
        try: gbp = fetch(a0)
        except Exception as e: continue
        cds, gseq = parse_gb(gbp)
        if not cds: continue
        arow = cand[1]; ung0 = arow.replace("-", ""); n0 = min(len(ung0), len(gseq))
        if sum(a == b for a, b in zip(ung0[:n0], gseq[:n0])) / max(1, n0) > 0.99 and abs(len(ung0) - len(gseq)) < 50: acc = a0; break
    if acc is None: print("NO ANNOTATED REF", v); continue
''')
rep('''        if r is None or r not in refpos: return "noncoding", "", 0''', '''        if r is None: return "unmapped", "", 0
        if r not in refpos: return "noncoding", "", 0''')
rep('cnt = Counter(); chk = Counter(); aln_cols = {}', 'cnt = Counter(); chk = Counter(); miss = Counter(); aln_cols = {}')
rep('''                chk["alt_found" if ok else "alt_missing"] += 1''', '''                chk["alt_found" if ok else "alt_missing"] += 1
                if not ok: miss[alt.upper()] += 1''')
rep('''noncod={cnt['noncoding']:4d}''', '''noncod={cnt['noncoding']:4d} unmapped={cnt['unmapped']:4d}''')
rep('''/{chk['alt_found']+chk['alt_missing']}", flush=True)''', '''/{chk['alt_found']+chk['alt_missing']} refacc={acc} missalt={dict(miss.most_common(3))}", flush=True)''')
open(p, "w").write(s); print("patched")
