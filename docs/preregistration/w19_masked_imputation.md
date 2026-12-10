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

Stage 1 ran on the study variant file. Sample selection returned 6,962 strains, the cohort size
reported in the paper, which identifies the file as the one the built matrix came from.

Measured, from `results/snp_missingness/summary.json`:

| quantity | value |
| --- | --- |
| variants kept after the indel and MAF filters | 111,808 |
| samples | 6,962 |
| overall fraction of calls absent | 0.8678 |
| per-variant missing rate, median | 0.9571 |
| per-variant missing rate, 90th percentile | 0.9876 |
| variants with more than 5 per cent missing | 111,272 of 111,808 |
| variants with more than 20 per cent missing | 109,310 of 111,808 |

Per strain, from `results/snp_missingness/per_sample_missingness.pkl`, the missing rate runs from
0.8081 to 0.9869 with a median of 0.8509. No strain falls below 0.50. The absence is spread
across the whole cohort rather than carried by a few poorly assembled strains.

The gate asked for overall missingness below 1 per cent of calls. It is 86.78 per cent. The gate
is a conjunction, so it fails on this clause alone and stage 2 runs.

The second clause, `m_hard - m_easy`, was not computed. It needs every determinant gene mapped to
the locus tag it sits on, and the committed files carry that mapping for 2 of the 109 determinant
genes in `results/determinant_matrix/` (gyrA and parC, via
`results/marker_gene_annotation/annotated_markers.csv`). A full locus tag to gene name table for
the pangenome is not in the repository. Because the clauses are joined by and, the uncomputed
clause cannot change the decision, which is already settled by the first. This is recorded as a
gap in what stage 1 could measure, not as a value.

What the number is not yet shown to mean: the reference here is a pangenome whose contigs are
gene length, so a call can be absent because the strain does not carry that gene at all, rather
than because the sequencing or the assembly failed. Under that reading the build does not only
blur "not called" into "matches the reference"; it blurs "this strain does not have this gene"
into "this strain has this gene and it matches the reference". Gene presence and absence is the
main signal for acquired resistance, so the conflation would bear directly on the drugs that
depend on acquired determinants. This reading is stated here as a hypothesis that stage 2 tests,
not as a result of stage 1. Stage 1 measured how often a call is absent. It did not establish why.
