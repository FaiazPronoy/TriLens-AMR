# W19. Is the two-group split caused by our imputation rather than by biology?

**Status:** written before any missingness was measured. Nothing in this file was chosen after
seeing a number. The design is in two stages, and stage 2 runs only if stage 1 passes its gate.

## Why

Section on data transformation sets missing genotype calls to the reference allele, following
the authoring group. A call fails most often on plasmids and other mobile elements that
assemble poorly from short reads, which is the same set of loci the four difficult antibiotics
depend on. The biological reading and the imputation artefact therefore predict the same
outcome on the same drugs, and no experiment reported so far separates them. This one is
designed to.

## Stage 1: measure the confound before removing it

A rerun costs a VCF restream and a retrain. It is only worth it if missingness is large enough
to matter, so we measure it first.

Stream the VCF once and record, per variant, the fraction of samples whose genotype is absent
or negative, which is exactly what `genotype_column` currently turns into a reference call.
Aggregate to the gene the variant sits in, using the same gene grouping the SNP view uses.

**Gate, fixed now.** Let `m_hard` be the mean per-gene missingness over the genes carrying the
determinants of the four large-gap drugs, and `m_easy` the same over the genes carrying the
determinants of the three small-gap drugs, taken from the determinant matrix already in
`results/determinant_matrix/`.

- If overall missingness is below 1% of calls **and** `m_hard - m_easy` is below 1 percentage
  point, the confound is too small to produce a 0.15 PR-AUC gap. We record that, stop, and
  report it as the answer: the imputation choice does not explain the two groups.
- Otherwise stage 2 runs.

Either outcome is reported. Stopping at stage 1 is a result, not an abandonment.

## Stage 2: rebuild with missingness visible, and retrain

Rebuild the SNP matrix with missing calls encoded as a distinct value rather than folded into
the reference, so the model can tell "not called" from "matches the reference". Everything else
is held fixed: the same MAF and indel filters, the same gene grouping, the same splits, the
same hyperparameters, the same seed. Retrain the neural lenses and the stack and recompute the
sequence-type holdout and the prevalence correction.

## Reading, fixed in advance

The comparison is the prevalence-corrected per-drug gap, small-gap group against large-gap
group, as reported in the main table.

- If the two groups stay separated with no interval crossing the band, the imputation choice is
  not what produces the split, and the mechanism account survives this test.
- If the large-gap drugs recover materially and the band closes, the split is at least partly
  our own artefact. The mechanism account in the discussion would then have to be rewritten as
  a claim about assembly rather than about biology, and the headline finding restated.
- If the large-gap drugs get worse, the encoding change has cost the model information and the
  test is inconclusive rather than supportive. We say so rather than claiming the first branch.

The determinant-call experiment is unaffected either way: it replaces the catalogue with
per-isolate calls and does not use the SNP view.

## Result

### Which file

The build records its own input in `data/processed/arcadia_v2_snp_matrix.pkl`: 2,451,184 records
streamed, 535,439 kept, minor allele frequency cut 0.01, missing calls set to the reference. Any
file measured here must reproduce those two counts to count as the study file. Matching the 6,962
strains is not enough, because every variant file from the same release carries the same strains.

### First attempt, on the wrong file

The first run used `split.vcf.gz` from the author's working folder, and a second used
`snps.vcf.gz`. Both stream about 884,000 records and keep 111,808, so neither is the study file.
Their numbers are kept in `results/snp_missingness_reduced_vcf/` as a record of the attempt and
are not the stage 1 result. On that reduced file 86.78 per cent of calls were absent. That figure
says nothing yet about the matrix the model was trained on.

### Rule for the gene groups, fixed before the study file was read

The determinant names in `results/determinant_matrix/` do not appear in the pangenome annotation
for acquired genes, so loci are grouped by drug class from `cds_eggNog.tsv` instead.

- beta-lactam: Description contains "beta-lactamase", or Preferred_name is ampC, ftsI, ompC or ompF
- aminoglycoside: Description contains "aminoglycoside"
- quinolone: Preferred_name is gyrA, parC, parE, marR, acrR, soxR or soxS, or Description contains
  "quinolone" or "pentapeptide repeat"
- folate: Description contains "dihydropteroate synthase" or "dihydrofolate reductase", or
  Preferred_name is folP

`m_hard` is the mean per-locus missing rate over beta-lactam and aminoglycoside loci, since three
of the four large-gap drugs are beta-lactams and the fourth is gentamicin. `m_easy` is the same
over quinolone and folate loci. A locus that falls in both sides is dropped from both. Ampicillin
is a small-gap beta-lactam, so the beta-lactam side is not clean, and this is stated rather than
corrected after the fact.

### Study file

`filtered_output.vcf.gz` from the Arcadia release, read from the author's own copy of the release
archive. It reproduces both recorded counts exactly, which identifies it as the file the committed
matrix was built from:

| check | build record | measured |
| --- | --- | --- |
| records streamed | 2,451,184 | 43,799 + 1,871,946 + 535,439 = 2,451,184 |
| variants kept | 535,439 | 535,439 |
| strains | 6,962 | 6,962 |

Measured, from `results/snp_missingness/summary.json`:

| quantity | value |
| --- | --- |
| overall fraction of calls absent | 0.8327 |
| per-variant missing rate, median | 0.9410 |
| per-variant missing rate, 90th percentile | 0.9869 |
| per-variant missing rate, maximum | 0.9899 |
| variants with more than 5 per cent missing | 533,056 of 535,439 |
| variants with more than 20 per cent missing | 519,131 of 535,439 |
| indels removed | 43,799 |
| variants removed by the MAF cut | 1,871,946 |

The gate asked for overall missingness below 1 per cent of calls. It is 83.27 per cent. The gate is
a conjunction, so it fails on this clause alone and stage 2 runs. The second clause,
`m_hard - m_easy`, cannot change that, and is reported separately when computed.

### What this means for the figure already in the paper

The paper states that 83.3 per cent of calls in our data are the reference allele. The measured
fraction of calls that are absent is 83.27 per cent. The two agree to within 0.03 percentage
points, which is what we would expect if the reference calls the paper counts are almost entirely
calls that were never made and were written as the reference by `genotype_column`. On that reading
the sentence describes the imputation, not the genotypes. This is stated as a reading that the
numbers are consistent with, and it is checked directly in stage 2, where the rebuilt matrix keeps
the two apart.

## Stage 2, how it is built: registered 24 December, before anything is rebuilt

Stage 1 has now been rerun and its gate failed again on the study file: 83.27 per cent of
calls absent, `m_hard` 0.8342 against `m_easy` 0.7981, a 3.6 point difference. Stage 2
therefore runs. These are the implementation choices, fixed here before any matrix is
rebuilt, because each of them could otherwise be chosen after seeing a result.

**The absent call is written as -1.** Allele indices start at 0, so -1 cannot collide with
one. It is not 2 or 3, which are real allele indices in this file.

**The variant filter stays on the folded column.** The minor-allele-frequency cut counts
`col == 0` as reference, and absent calls sit in that 0 today. If the distinct value entered
before the filter, the kept set would move and stage 2 would be measured on a different set
of variants. The build therefore computes the filter on the folded column exactly as the
study build did, and writes -1 only into the columns that are kept. With `--missing-value 0`
the build is bit-identical to the study build, which is what makes this checkable.

**The gene selection is reused, not recomputed.** Gene selection ranks genes with a
statistic computed on the matrix, so rerunning it on the new encoding would change which
genes are selected, and the pre-registration holds the gene grouping fixed. The existing
`arcadia_v2_gene_filtered.pkl` supplies the genes, the column order and
`snp_positions_filtered`; only the values behind them are re-read from the rebuilt matrix.

**The check that the rebuild changed nothing else.** Re-reading must leave every called cell
as it was. The re-encode refuses unless the cells that are not absent are identical to the
existing file, cell for cell, and it reports the count of cells that moved from 0 to -1.
That count must equal the absent-call count stage 1 measured on the same variants. If either
test fails, the rebuild is wrong and nothing is trained on it.

**Nothing downstream is changed.** The lenses read the raw blocks, `X_snp[:, s:e]`, so -1
reaches the model without any other edit, which is what the stage asks for. `n_nonref` counts
`> 0` in both builders, so it keeps its meaning. `mean` and `var` shift where calls are
absent, which adds a missingness signal rather than removing one. The feature count stays
four per gene, so the architecture is untouched.

**One consequence, recorded now.** A gene block whose cells are all absent has `max` -1
where it had 0. That is rare and is itself the honest statement that nothing was called
there, and it is not treated as a fault if it appears.

**The reading is the one already registered above and is not revisited.**

## Build note, 24 December, after the first attempt

The build above was first written as one notebook. It was run and stopped before any model
was trained. Two things were learned, and both are recorded here because they changed how
the stage is run, not what it measures.

The rebuild reproduced the registered filter exactly: 2,451,184 records streamed, 43,799
indels and 1,871,946 rare variants removed, 535,439 kept, the same counts stage 1 recorded.
The gene-filtered block was then re-read with `columns_not_found` 0, `called_cells_changed`
0 and `absent_cells_that_were_not_reference` 0, so every gate in the section above passed on
the real data. The absent fraction inside the kept block is 0.8219.

The run then stopped at its own guard, because the cell that puts the rebuilt blocks in
place was emitted after the first of the two re-reads instead of after both, so the lineage
holdout block did not yet exist. No model was trained on a half-built set; the guard is what
stopped it.

The rebuild took 140.8 minutes on the machine that also holds the matrix, and the five
training steps take 9 hours 46 minutes, which together exceed the 12-hour limit on a single
notebook. The stage is therefore run as two notebooks: the rebuild and the two re-reads in
`stage24a`, which carries the two re-read blocks forward as its output, and the same five
training steps and the two parts of step 14 in `stage24b`, which puts those blocks in place
before the first of them. Nothing in the design, the encoding, the filter, the gene
selection or the reading changes. The intermediate 3.95 GB matrix is not carried between the
two, because nothing downstream reads it.

## Amendment, 25 December, made after a failure and recorded as such

The section above says "Nothing downstream is changed". That was checked for the lenses and
for the gene statistics. It was not checked for the classical arm, and there it is false.
The first stage 2 training run proved it: the lineage classical arm stopped after 2.3
minutes with

    File "trilens/experiments/classical_stack.py", line 143, in _train_xgb_raw_chi2
    File "sklearn/feature_selection/_univariate_selection.py", line 268, in chi2
    ValueError: Input X must be non-negative.

This amendment is therefore made with the failure already seen, which is the weakest kind of
amendment there is, and it is written here before the rerun so that the record shows when it
was decided and on what.

**What the arm does.** One of the five classical base learners, `XGB-raw-chi2`, chooses the
SNP columns it will train on in two steps: a variance filter (`_variance_chunked`), then a
chi2 ranking (`_chi2_chunked`). Only after that does XGBoost fit. An absent call written as
-1 breaks the second step outright, and it silently changes the first, because a column
holding -1 has a different variance from the same column with those cells folded into the
reference.

**What is changed.** Both selection steps now run on the folded view, `max(X, 0)`. That is
exactly the matrix the study selected on, so the columns chosen are the study's columns. The
model that follows still trains on the data with the absent calls in it. The change is
switched on by `TRILENS_SELECT_ON_FOLDED=1`, which only the two stage 2 training commands
set; with the variable unset every path behaves as it did before, so no committed result
moves.

**Why this reading and not another.** W19 asks whether making an absent call visible *to the
model* changes the result. Letting the encoding also move which columns are selected would
mix that question with a second one, and the paper could then not say which of the two any
difference came from. Holding the selection at the study's and changing only what the model
sees keeps one thing varying.

**What was rejected.** Shifting the matrix by one for chi2 (`X + 1`) changes the ranking in a
way nobody has characterised. Dropping `XGB-raw-chi2` for stage 2 changes the arm's
composition, so the comparison with the study would no longer be like for like.

**Evidence that the fold restores the study's selection.** On a matrix with absent cells, the
folded chi2 statistics and the folded variances are equal, exactly and not approximately, to
those computed on the study matrix, and the unfolded variances are not. The checks are in
`tests/test_select_on_folded.py`.

**What this does not fix.** The claim "nothing downstream is changed" was made without
checking every arm. The arms are now checked: the neural branches read the raw blocks, the
gene statistics count `> 0`, step 13 stacks saved predictions and retrains nothing, and the
classical arm is the one place that needed this amendment.

## Stage 2 result, read against the branches registered above

The run is `stage24b missing visible` version 4, code `8459c2a`, on the matrix rebuilt by
`stage24a missing rebuild`. The files are in `results/w19_missing_visible/`.

The registered quantity is the prevalence-corrected per-drug gap,
`adj_gap = random_split_full_stack - pr_auc_matched`. The interval on it is carried from the
bootstrap interval on `pr_auc_matched`.

| drug | group | study adj_gap [lo, hi] | stage 2 adj_gap [lo, hi] |
|------|-------|------------------------|--------------------------|
| AMP  | small | 0.0135 [0.0010, 0.0235] | 0.0146 [0.0029, 0.0242] |
| CIP  | small | 0.0257 [0.0102, 0.0426] | 0.0293 [0.0100, 0.0501] |
| SXT  | small | 0.0248 [0.0052, 0.0364] | 0.0276 [0.0098, 0.0388] |
| AMC  | large | 0.1894 [0.1633, 0.2085] | 0.1982 [0.1692, 0.2190] |
| GEN  | large | 0.2393 [0.1851, 0.3028] | 0.2374 [0.1791, 0.3014] |
| CTX  | large | 0.1521 [0.1164, 0.1871] | 0.1531 [0.1148, 0.1900] |
| CAZ  | large | 0.1814 [0.1424, 0.2263] | 0.1864 [0.1491, 0.2306] |

**The first branch.** The two groups stay separated and no interval crosses between them.
In stage 2 the highest upper bound in the small-gap group is 0.0501 and the lowest lower
bound in the large-gap group is 0.1148, so the two sets of intervals are disjoint, as they
are in the study, where the same two numbers are 0.0426 and 0.1164. The separation measured
as the smallest large-gap value minus the largest small-gap value is 0.1264 in the study and
0.1238 in stage 2.

By the reading fixed in advance, the imputation choice is not what produces the split, and
the mechanism account survives this test.

**The second branch did not happen.** No large-gap drug recovered materially. The largest
movement in that group is AMC, 0.1894 to 0.1982, in the direction of a wider gap, not a
closing one. Nothing approaches the band.

**The third branch did not happen either, and this was checked rather than assumed.** The
registration says that if the large-gap drugs get worse the test is inconclusive rather than
supportive. Three of the four large-gap gaps are wider by between 0.0010 and 0.0088 and one,
GEN, is narrower by 0.0019. Every one of the seven stage 2 values falls inside the study's
own interval for that drug, so none of these movements is distinguishable from the noise the
study already carries. The encoding change has not visibly cost the model information.

**What this does not establish.** The test says the split is not an artefact of folding
absent calls into the reference. It does not establish the mechanism account itself, which
rests on the other evidence in the paper. It also says nothing about the phylogroup arm,
which stage 2 did not run.
