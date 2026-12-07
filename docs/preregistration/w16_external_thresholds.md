# W16. Does choosing the decision threshold lower clinical errors on the external cohort?

**Status:** the selection rule, the population and the comparison were fixed before any threshold or
error rate was read. The per-drug error rates at the fixed threshold were already known from W14.

## Why

W14 reports very major error rates on the frozen external cohort that do not meet the regulatory
benchmarks. Those rates are all measured at a score of 0.5, which is a convention and not an
operating point. If the model's ranking is good but its threshold is in the wrong place, the error
rate is a property of the convention rather than of the model. This separates the two.

## Inputs

- `results/external_cohort_screen/candidates.tsv.gz`, the frozen external cohort
- `results/external_cohort/primary_ri/scores.csv.gz`, per-isolate out-of-sample scores
- `results/determinant_matrix/acquired.csv` and `point.csv` for the training vocabulary
- labels from `AST_phenotypes`, R and I counted resistant

Population: 10,232 isolates, 62 BioProjects, six drugs. Cefotaxime is not in the external cohort.

## Selection rule, fixed in advance

For each BioProject in turn, the threshold is the smallest value on a 0.02 to 0.98 grid whose major
error rate on the **other** BioProjects is at most 0.03. It is then applied to that BioProject. No
label of a scored isolate takes part in choosing its own threshold. Where the other BioProjects hold
fewer than 20 susceptible or 5 resistant isolates the fixed 0.5 is used.

Smallest-with-ME-at-most-0.03 is the threshold that minimises very major errors subject to the major
error benchmark, because the major error rate falls as the threshold rises.

## Result (`trilens/analysis/external_threshold.py`, `results/external_threshold/`)

Arm AP, acquired plus point calls.

| Drug | VME at 0.5 | VME, chosen | ME at 0.5 | ME, chosen |
|---|---|---|---|---|
| AMP | 0.123 | 0.126 | 0.032 | 0.030 |
| CIP | 0.281 | 0.219 | 0.011 | 0.032 |
| AMC | 0.331 | 0.371 | 0.058 | 0.032 |
| SXT | 0.082 | 0.087 | 0.037 | 0.031 |
| GEN | **0.628** | **0.180** | 0.002 | 0.029 |
| CAZ | 0.401 | 0.641 | 0.077 | 0.048 |

The last column is the major error rate the chosen threshold actually produces on the held-out
project, read from `external_threshold.csv`. It is not the 0.03 the rule selects on, because that
constraint is met on the other 61 projects and need not hold on the one held out. An earlier version
of this table printed the selection constraint in that column. Ceftazidime is the drug where the two
part company: its chosen threshold meets 0.03 on the projects it was chosen from and gives 0.048 on
the project it is applied to, so ceftazidime misses the major error benchmark after the change as
well as before it.

**Gentamicin is the finding.** Its very major error rate falls from 0.628 to 0.180 while its major
error rate stays under the benchmark, rising only from 0.002 to 0.029. At 0.5 the model was
declining to call gentamicin resistance at all; the ranking held the signal and the convention threw
it away. The number W14 reports for gentamicin is a property of the threshold, not of the model.

Ciprofloxacin also improves, 0.281 to 0.219. Amoxicillin-clavulanate and ceftazidime get worse,
because at 0.5 their major error rates were already above 0.03, so the constraint pushes their
thresholds up and trades very major errors for major ones. Their fixed-threshold numbers were never
meeting the benchmark in the first place.

## What this does not show

Even with thresholds chosen this way the determinant rule still has the lower mean very major error
rate, 0.152 against 0.271, at a higher mean major error rate, 0.072 against 0.034. The model wins on
ranking and loses on clinical errors, and that disagreement is itself worth reporting.
