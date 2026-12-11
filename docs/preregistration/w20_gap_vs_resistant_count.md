# W20. Is the two-group split just a per-drug sample-size effect?

**Status:** written before the correlation was computed. Nothing in this file was chosen after
seeing a number.

## Why

The paper splits seven drugs into a small-gap group and a large-gap group and reads the split as
a statement about where the causing gene sits. A referee will offer a cheaper reading first: the
large-gap drugs may simply be the ones with fewer resistant strains in the holdout, so their
PR-AUC is estimated from less positive signal and falls further. The prevalence correction
already resamples the holdout to the training prevalence, which addresses prevalence as a scale
effect. It does not test whether the raw count of resistant strains tracks the gap. This does.

## What is computed

From `results/prevalence_invariant_metrics/prevalence_invariant_metrics.csv`, for each of the
seven drugs:

- `gap` = PR-AUC on the random split minus PR-AUC on the sequence-type holdout, full stack
- `n_resistant` = holdout `n_test` times holdout `prevalence_pct` / 100
- Spearman rank correlation between `gap` and `n_resistant`, and between `gap` and holdout
  `prevalence_pct`, each with its p-value

Spearman rather than Pearson, because seven points and no reason to expect a linear form.

## Reading, fixed in advance

With seven drugs the test has little power, and that is stated with the result rather than
discovered afterwards.

- If the correlation is strong and negative (rho at or below -0.70) and p is below 0.05, the
  cheaper reading survives and the two-group account must be rewritten as a statement about how
  many resistant strains each drug has.
- If the correlation is weak (absolute rho below 0.50), the count of resistant strains does not
  order the drugs the way the gap does, and the cheaper reading is not supported. This does not
  prove the mechanism account; it removes one competing explanation.
- Anything between those two is reported as inconclusive on seven points, and neither reading is
  claimed.

Whichever way it comes out is reported, and the group membership of each drug is printed beside
the numbers so a reader can see the ordering rather than take the coefficient on trust.

## Result

To be filled once run.
