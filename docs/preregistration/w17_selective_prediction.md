# W17. Can the model be certified to clinical benchmarks if it is allowed to decline?

**Status:** the metrics, the coverage range, the comparison and the pass rule were fixed before any
curve was computed. The per-drug error rates at full coverage were already known from W14.

## Why

W14 and W16 both leave the external cohort short of the regulatory benchmarks. A model that
declines the cases it cannot place may still be deployable, so the question is at what coverage the
benchmarks are met, and whether declining on novelty earns more coverage than declining on low
confidence.

Stated in advance: abstaining lowers error by construction and is not a finding. The finding, if
there is one, is the coverage at which the benchmark is met and whether novelty beats confidence.
This is a decision layer and says nothing about the three-branch network.

## Inputs

- `results/external_cohort_screen/candidates.tsv.gz` and
  `results/external_cohort/primary_ri/scores.csv.gz`
- `results/determinant_matrix/acquired.csv` and `point.csv` for the training vocabulary

Population: 10,232 isolates, 62 BioProjects, 40,005 isolate-drug pairs over six drugs. Calls are
made at a score of 0.5. Benchmarks are the ones already in use: major error below 0.03 and the
Clopper-Pearson upper 95% bound of very major error below 0.075.

**Deviation, recorded:** this document named the linear arm. The committed score file carries arms
`AP`, `A`, `M` and `R` only, with no linear arm, so the gradient-boosting `AP` arm was used.

## Rules compared

| Rule | Declines when |
|---|---|
| confidence | the score sits closest to the call threshold. The baseline every rule must beat |
| novelty | the isolate carries an acquired symbol absent from the training vocabulary, otherwise by nearest-training-strain Hamming distance in determinant space |

## Endpoint and rule

Certified coverage is the largest coverage in the range 1.00 down to 0.30 at which pooled major
error is below 0.03 and the pooled very major upper bound is below 0.075. The endpoint is certified
coverage under novelty minus certified coverage under confidence.

- **Pass:** the difference is at least 0.05 with its interval above zero.
- **Fail:** below that. A learned abstention head is then not pursued either, because a head that
  cannot beat novelty or confidence has no claim.

## Result (`trilens/analysis/selective_prediction.py`, `results/selective_prediction/`)

**Fail.** Neither rule certifies anywhere in the pre-registered range, so the difference is
undefined and the rule cannot be met. The learned head is not pursued.

Extending the range below its pre-registered floor, reported as exploratory: declining on confidence
first certifies at coverage **0.17**, which means declining five isolate-drug pairs in six.
Declining on novelty never certifies, down to coverage 0.05.

## What the paper may say

On a frozen external cohort, prediction from determinant calls cannot be certified to the
regulatory error benchmarks at any coverage a laboratory would accept, and selective prediction does
not rescue it. Novelty in determinant space is a worse basis for declining than the model's own
confidence, so the cases the model gets wrong are not mainly the ones that look unfamiliar.

Note that W16 reaches a different and narrower conclusion about thresholds: for gentamicin the fixed
0.5 threshold was itself the problem. The two are consistent. Moving the threshold fixes one drug's
operating point; declining cases does not fix the cohort's certification.
