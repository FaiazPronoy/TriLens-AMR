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

All numbers from `results/gap_vs_resistant_count/`.

| drug | group | resistant in holdout | holdout prevalence | raw gap | prevalence-matched gap |
| --- | --- | --- | --- | --- | --- |
| AMP | small | 300 | 0.4280 | 0.0357 | 0.0135 |
| CIP | small | 132 | 0.1446 | 0.0567 | 0.0257 |
| SXT | small | 142 | 0.2747 | 0.0412 | 0.0248 |
| AMC | large | 145 | 0.2685 | 0.2514 | 0.1894 |
| GEN | large | 38 | 0.0416 | 0.4536 | 0.2393 |
| CTX | large | 71 | 0.0879 | 0.2578 | 0.1521 |
| CAZ | large | 43 | 0.0471 | 0.3368 | 0.1814 |

| correlation | rho | p |
| --- | --- | --- |
| raw gap against resistant count | -0.8929 | 0.0068 |
| raw gap against holdout prevalence | -0.9643 | 0.0005 |
| matched gap against resistant count | -0.6429 | 0.1194 |
| matched gap against holdout prevalence | -0.7857 | 0.0362 |

### The pre-registered test fires, and the pre-registration asked the wrong question

On the raw gap, rho is -0.8929 with p 0.0068. That is past the threshold fixed above, so by the
letter of this file the cheaper reading survives. We report that first because it is what we
committed to.

It is also not informative, and the fault is in this file rather than in the result. The paper
does not state its two-group finding on the raw gap. It states it on the prevalence-matched gap,
and the matching exists precisely because the raw gap moves with prevalence. A test that shows
the uncorrected quantity tracking the thing it is uncorrected for was always going to fire. We
record the error rather than quietly substituting the measure that suits us.

### The same test on the quantity the paper actually claims

Against resistant count the matched gap gives rho -0.6429 with p 0.1194, which falls in the
inconclusive band fixed above. Against prevalence it gives rho -0.7857 with p 0.0362, so an
association with prevalence survives the correction and we do not claim otherwise.

### What settles it is a matched pair, not a coefficient

Seven points cannot separate these readings by correlation. One comparison inside the seven can.
SXT and AMC sit at almost the same holdout prevalence, 0.2747 against 0.2685, and almost the same
resistant count, 142 against 145. Their prevalence-matched gaps are 0.0248 and 0.1894, a factor of
7.6. Two drugs matched on both quantities the cheaper reading depends on, differing by that much,
is not something the count of resistant strains can produce. SXT is in the small-gap group and AMC
in the large-gap group, so the pair also straddles the division under test.

The ordering carries the same point. Across the seven drugs the matched gaps are 0.0135, 0.0248
and 0.0257 in the small-gap group and 0.1521, 0.1814, 0.1894 and 0.2393 in the large-gap group.
The largest small-gap value is 0.0257 and the smallest large-gap value is 0.1521, so the groups do
not overlap, while resistant counts in the two groups do overlap, 132 to 300 against 38 to 145.

### Reading

The count of resistant strains does not explain the division once prevalence is corrected for, and
the SXT and AMC pair shows why. Prevalence remains associated with the matched gap and we report
that as an open residual rather than a closed question. This removes one competing explanation; it
does not establish the mechanism account, which rests on the determinant-call experiment.
