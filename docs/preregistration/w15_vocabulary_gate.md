# W15. Is there room for a back-off over determinant symbols on unseen sequence types?

**Status:** the threshold and the decision rule were fixed before the counts were read, and the
secondary column was marked as not deciding before any number was seen.

## Why

A view that generalises across determinant symbols, whether a family-level back-off or an embedding
of the reference protein behind each symbol, can only help where the held-out folds carry
determinants the training folds never saw. If they do not, such a view can only restate what the
determinant columns already hold. This measures that share before anything is built.

## Inputs

All committed; no processed data and no GPU.

- `results/data_inventory/pd_amr_joined.tsv.gz`, tokenised exactly as
  `trilens/determinants/determinant_matrix.py` does, with the same software and database filter,
  restricted to the strains in `results/determinant_matrix/acquired.csv`
- symbols taken raw, before the five-carrier column filter; point symbols as `symbol|POINT`
- `results/fold_splits/st_grouped_5fold.json`
- `results/data_inventory/strain_table.csv`, R and I counted resistant
- rule relevance from `RULES[drug]` in `trilens/experiments/external_cohort.py`

**Training vocabulary for test fold k:** every symbol carried by at least one strain outside fold k,
which follows the repository's training definition at `determinant_rescue.py:88` and therefore
includes strains whose sequence type is unknown. This changes the counts, so it is fixed here rather
than left to the implementation.

## Rule

- **Pass:** the blind share reaches 3% for at least one drug. A symbol-level back-off is then worth
  building.
- **Fail:** below 3% for every drug. It is dead and nothing further is run for it.

## Result (`trilens/analysis/vocabulary_gate.py`, `results/vocabulary_gate/`)

5,072 strains have a determinant table; 4,662 are scored on these folds.

| Drug | Resistant | Blind | Share | Blind, fewer than 5 carriers | Share | No rule-relevant symbol | Share |
|---|---|---|---|---|---|---|---|
| AMP | 1,863 | 8 | 0.43% | 18 | 0.97% | 108 | 5.80% |
| CIP | 731 | 0 | 0.00% | 1 | 0.14% | 25 | 3.42% |
| AMC | 586 | 6 | 1.02% | 11 | 1.88% | 370 | **63.14%** |
| SXT | 922 | 4 | 0.43% | 9 | 0.98% | 77 | 8.35% |
| GEN | 386 | 1 | 0.26% | 2 | 0.52% | 97 | **25.13%** |
| CTX | 265 | 7 | 2.64% | 12 | 4.53% | 44 | **16.60%** |
| CAZ | 316 | 7 | 2.22% | 18 | 5.70% | 56 | **17.72%** |

**Fail.** Every drug is below 3%. The secondary column puts CTX at 4.53% and CAZ at 5.70%, above the
line, and that column was marked as not deciding before it was read. It is reported and not used.

The blind strains are mostly carbapenemase: four of the seven for CTX and for CAZ carry `blaKPC-2`
or `blaKPC-4`, and the single gentamicin one carries `rmtC`. Their families are absent from training
as well, so a family-level back-off could not have reached them either.

## The residual the last column locates

For amoxicillin-clavulanate, 63% of resistant strains carry no rule-relevant determinant at all; for
gentamicin 25%, ceftazidime 18% and cefotaxime 17%. No representation built over called symbols
reaches those strains.

## Amendment: recomputed on the full call set

After AMRFinderPlus was run on every assembly (`results/determinant_matrix_bvbrc/`, 6,961 strains,
96 acquired and 100 point columns, against 5,072 strains with 89 and 82 from Pathogen Detection),
the last column was recomputed. Both columns below read carriage from the matrices themselves, so
they are comparable with each other but not with the table above, which read raw symbols before the
five-carrier filter.

| Drug | Resistant, PD | No rule symbol | Resistant, full | No rule symbol |
|---|---|---|---|---|
| AMP | 1,863 | 6.33% | 2,180 | 6.83% |
| CIP | 731 | 3.56% | 1,205 | 2.74% |
| AMC | 586 | 64.68% | 1,100 | **64.45%** |
| SXT | 922 | 9.00% | 1,016 | 8.37% |
| GEN | 386 | 25.65% | 575 | 20.52% |
| CTX | 265 | 20.00% | 635 | 11.81% |
| CAZ | 316 | 21.84% | 625 | 14.72% |

Amoxicillin-clavulanate does not move, 64.68% against 64.45%, with the resistant count nearly
doubled, so its residual is not an artefact of incomplete calling. The other three fall, so part of
theirs was missing calls. The paper quotes the full call set and states the population.

The blind share cannot be recomputed this way: both matrices drop columns with fewer than five
carriers, so no symbol in them can be unseen across four of five folds and the count is zero by
construction. The pre-registered decision stands on the population it was registered for.
