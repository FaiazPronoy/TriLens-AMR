# W19 stage 2, the result

Pre-registration: `docs/preregistration/w19_masked_imputation.md`.

These files come from the Kaggle run `stage24b missing visible` version 4, code
`8459c2a92adcc2ffe23b693b5fd99d07a55c8195`, on the SNP matrix rebuilt by
`stage24a missing rebuild` with an absent genotype call written as -1 instead of folded
into the reference allele.

| file | what it is |
|---|---|
| `split_comparison.csv` | per-drug PR-AUC, random split and lineage holdout (step13) |
| `split_comparison_random.csv` | the random-split arm's own table |
| `matched_prevalence.csv` | holdout resampled to the training prevalence (step14 matching) |
| `CODE_VERSION.txt` | the commit the run cloned |
| `COMPLETE.txt` | the one step that failed, and why it was expected to |

The study's own versions of the first and third are in `results/trilens_stack_lineage/` and
`results/diagnostics/`. The reading compares the two.

The registered quantity is the prevalence-corrected per-drug gap:

    adj_gap = random_split_full_stack (split_comparison.csv)
            - pr_auc_matched          (matched_prevalence.csv)

`COMPLETE.txt` names one failed step, `step14 --part invariant_metrics`. It needs phylogroup
results this stage does not produce, and its arm reads a third gene-filtered block that was
never re-encoded, so it would have mixed the two encodings. The registered reading does not
use it.
