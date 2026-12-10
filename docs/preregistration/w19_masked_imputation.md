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
