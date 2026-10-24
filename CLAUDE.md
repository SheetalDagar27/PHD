# Project handoff: emerging-variant prediction for plant RNA viruses

Owner: Sheetal Dagar, PhD scholar, ICAR-IASRI. Thesis: "Artificial Intelligence Based Model to Predict Emerging Genetic Variants of Plant RNA Viruses".
Objectives: (1) AI model for emerging variants, (2) web app, (3) in-silico functional impact of key mutations.
Status on 24 Oct 2026: Objective 1 complete at site level; lineage level tested and negative; Objectives 2 and 3 are future planned work.

## Working rules
- Give the user one step at a time and cross-check each stage before moving on.
- Research text: formal academic style, no personal pronouns, objectives start with "To...", "future planned work" framing.
- Word documents: Times New Roman, justified, grey headings (66,66,66), no page numbers.
- Do not change script logic without saying so. Do not hide AI assistance; recommend declaring it per institute and journal policy.
- Never commit data folders (alignments, networks, GenBank cache, models). Commit scripts, small result tables, documentation.

## Environment
- WSL Ubuntu, project root `/home/adminsheetal27/PHD` (`~/PHD`). Scripts run from `~/PHD/scripts`. `PHDROOT` env var overrides the root.
- Tools: MAFFT, snp-sites, McAN (`/home/adminsheetal27/agri_imp/current/McAN/build/McAN`), Python 3 with numpy, scipy, scikit-learn, pandas, joblib, matplotlib.
- scikit-learn version matters for loading `.joblib` models: retrain on the machine that scores.
- NCBI efetch is used for GenBank records and collection dates (needs internet; 0.5 s delay per record).

## Folder layout (under ~/PHD)
meta data ncbi/ (input csv) | 01_filtered_fasta | 02_aligned_fasta | 03_snp_results | 04_metadata (corrected dates) | 04_metadata_old_releasedates | 05_mcan_networks/<virus>/ | 06_features | 07_ml_results | 08_temporal | 09_annot (genbank/, mutation_classes.tsv) | 10_scorer (v1) | v3/ (10_scorer_v3, results, testdata) | scripts/ (+ archive/) | logs | collection_dates.tsv | virus_names.json

## Pipeline order and scripts (all in scripts/)
1. convert_metadata.py -> 04_metadata/<virus>.tsv (cols: *, accession, date, country, *, *). fetch_collection_dates.py corrects dates from GenBank collection_date.
2. run_mafft.py (mafft --auto) -> 02_aligned_fasta
3. run_snpsites.py (snp-sites -v) -> 03_snp_results
4. run_mcan.py (McAN siteMask -q 0.001, then network -T) -> 05_mcan_networks/<virus>/Hap_out.tsv
5. extract_features.py, label_features.py, diag_features.py, run_ml_lovo.py, run_ml_lovo_rank.py (accession-label baseline)
6. annotate_mutations.py (+ annot_lib.py) -> 09_annot/mutation_classes.tsv
7. Designs: temporal_pipeline.py (A), rising_pipeline.py (B), hirisk_pipeline3.py (C, with leave-one-family-out), novelty_spread_test.py (E). Env vars NULL=1 (shuffled dates), FRAC, SUF.
8. Site model (D): site_pipeline.py, site_pipeline2.py, site_pipeline3.py (+ site_lib.py, fam_def.py, summarise_site3.py).
9. recomb_screen.py (permutation screen; `--selftest`).
10. Final model v3: validate_v3.py -> train_final_model_v3.py -> score_isolate_v3.py; heldout_check_v3.py. Version 1: train_final_model.py, score_isolate.py.
Full table with inputs and outputs: Pipeline_Documentation.docx.

## Key definitions
- Cutoff year per virus: at least 15 isolates before and 8 after; pre-cutoff share closest to 70% (FRAC).
- Dates: real collection date for 5,829 of 6,786 records (86%); 957 set to Unknown (922 none, 35 ranges) and skipped by dfrac() (returns None).
- Site label: candidate = column invariant before cutoff, coverage >= 0.5 in both periods; positive = new nucleotide in >= 2 post-cutoff sequences; exactly 1 excluded; up to 3,000 sites per virus.
- Features (24): neighbourhood 7 (rank-normalised within virus), codon frame and base 6, codon annotation 8, amino-acid change 3 (hydropathy, volume, charge; v3).
- Validation: leave-one-virus-out, leave-one-family-out (fam_def.py), shuffled-date controls, bootstrap CI over viruses. Compare AUC only between real and shuffled data (class balance changes).
- Yes/no output: top 10% of a virus's sites by predicted risk = high-risk flag.

## Results to preserve
- 42 viruses, 6,730 genomes (75% length filter); about 98% of haplotypes are singletons.
- Lineage level not supported: haplotype growth real 0.67-0.68 vs shuffled 0.68-0.69; rising alleles 0.613 vs 0.551; network growth (LOFO) 0.72 vs shuffled 0.85; novelty to spread 0.53 and 0.45 (strict, 7 viruses).
- Accession label (strict) LOVO: best rank-normalised RF pooled AUC 0.633, per-virus 0.560, MCC 0.191.
- Site model v3, leave-one-family-out, 36 viruses: RF AUC 0.810 (95% CI 0.786-0.833), LR 0.789, average 0.803; flag precision 0.089 vs base rate 0.017, recall 0.499, enrichment 4.99x.
- Held-out isolates (153 isolates, 34 viruses): AUC 0.712 (0.678-0.744), 33/34 above 0.5; novel alleles in top 10% sites: 12.1% (10% by chance).
- Time-specific excess over shuffled control is small (+0.02 to +0.03; non-synonymous +0.03 to +0.05). Signal is mostly site mutability (codon degeneracy, third codon position).
- Final training set: 110,725 sites, 1,817 positives, 37 viruses. Final model: random forest, 300 trees, depth 6, min leaf 20, balanced classes.
- Recombination screen: 38 of 42 flagged; not proof (genealogy clustering); confirm with RDP5 or 3SEQ.

## Known issues and caveats
- Recombination was not screened in the original pipeline; PVX alignment coverage still to check.
- Null control changes pre/post sizes and base rate: AP and lift are not comparable, AUC only. Site design used 5 null seeds.
- Single-study surveys dominate some viruses; all 42 viruses are monopartite.
- `python3 -I` blocks sibling imports; run scripts without -I. pandas: read nulls with `keep_default_na=False, na_values=["","nan","NaN"]`.
- Long jobs buffer stdout; check with `pgrep`, run each background job once.

## Automation goals for Claude Code
1. Add a Makefile or `run_all.sh` that runs steps 1-10 in order per virus, skipping steps whose outputs exist, with logs in `logs/`.
2. Add a config file (root path, FRAC, seeds, tool paths) instead of hard-coded `~/PHD`.
3. Add smoke tests: py_compile all scripts; `recomb_screen.py --selftest`; v3 scorer on `v3/testdata/PVY_heldout_isolate.fasta`.
4. Keep outputs identical: compare result tables before and after any refactor.
5. Then: web app around `score_isolate_v3.py` (Objective 2); non-synonymous site ranking and structure work (Objective 3).

## Open decisions (ask the user)
- Model name (options: ViruSEQ-H SiteRisk (recommended), PRV-MutRisk, EMS-PRV, PlantVarScore).
- Next job: update supervisor note with v3 results, build the web app, or draft the paper.

## Deliverables already made
Pipeline_Documentation.docx, PHD_scripts.zip (36 scripts, comments tidied, logic unchanged), Emerging_Variants_Committee_Presentation.pptx (21 slides), Objective1_Revision_Note.docx, v3_package.zip.
