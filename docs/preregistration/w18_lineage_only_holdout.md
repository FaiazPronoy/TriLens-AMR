# W18. How far does a lineage label alone get you on held-out lineages?

**Status:** the features, the split, the learners, the metric and the reading below were fixed
before the holdout numbers were computed. The random-split version of this baseline was already
known from the comparison table (mean PR-AUC 0.2912).

## Why

The claim this work rests on is that a model trained on a clonal collection learns lineage
rather than mechanism. The one baseline that measures that directly is a model given nothing
but the lineage label, and the comparison table records it as not run on the sequence-type
holdout, which is the split the claim is about. Filling that cell is the cheapest way to make
the claim falsifiable.

## Inputs

- `results/data_inventory/strain_table.csv` for `phylogroup` and the seven drug labels
- `results/lineage_holdout_split/split.json` for `train_idx`, `val_idx`, `test_idx`

## Design

Features are the phylogroup one-hot encoding and nothing else, exactly as in the random-split
baseline. Train on `train_idx` + `val_idx`, test on `test_idx`, per antibiotic, dropping
strains with no label for that drug. Learners: logistic regression and gradient boosting, as
in the random-split version. Metric: PR-AUC per drug and the unweighted mean over the seven.

## Reading, fixed in advance

The held-out sequence types are absent from training by construction, so a lineage-only model
can generalise only through phylogroup, which is coarser than sequence type.

- If the lineage-only baseline lands far below the full model, that is the expected result and
  it bounds the trivial-signal floor on this split. It does not by itself prove the full model
  uses mechanism.
- If it lands close to the full model, the finding reverses: on unseen lineages the full model
  would be doing little more than a phylogroup lookup, and the architecture sections would have
  to be rewritten around that.
- If it beats the full model on any drug, that drug's result is not evidence of anything
  mechanistic and must be reported as such.

Prevalence differs between the random split and the holdout, so the two baseline numbers are
not comparable as levels. Only each one against its own full-model column is.

## Result

Run on 2026-12-10. The expected branch of the reading above.

Mean PR-AUC over the seven drugs is 0.2281 for the lineage-only baseline against 0.6454 for
the full stack, a gap of 0.4173. In normalised average precision, which removes the prevalence
each drug carries on this split, the baseline is +0.0502 against the full stack's +0.5836. The
full stack is higher on every one of the seven drugs.

| Antibiotic | test prevalence | lineage-only PR-AUC | full stack PR-AUC | lineage-only nAP |
|---|---|---|---|---|
| AMP | 0.4280 | 0.4221 | 0.9074 | -0.0103 |
| CIP | 0.1446 | 0.3221 | 0.9183 | +0.2075 |
| SXT | 0.2747 | 0.3055 | 0.8011 | +0.0425 |
| CTX | 0.0879 | 0.1636 | 0.6465 | +0.0830 |
| CAZ | 0.0471 | 0.0592 | 0.4863 | +0.0127 |
| AMC | 0.2685 | 0.2724 | 0.5025 | +0.0053 |
| GEN | 0.0416 | 0.0519 | 0.2557 | +0.0108 |

The baseline sits below its own no-skill floor on ampicillin and within 0.05 nAP of it on
amoxicillin-clavulanate, gentamicin, ceftazidime and trimethoprim-sulfamethoxazole. Only
ciprofloxacin at +0.2075 and cefotaxime at +0.0830 carry lineage signal worth the name.

What this does and does not settle. It rules out the reading that the full stack's holdout
score is a phylogroup lookup: a phylogroup lookup scores 0.2281 on this split. It does not
show that the full stack uses mechanism, which is what W06 addresses. Phylogroup is coarser
than sequence type, so this is a floor for lineage information that survives the holdout, not
a ceiling for lineage information in general.

Logistic regression and gradient boosting agree to within 0.0006 on every drug, so the result
is not a learner artefact.
