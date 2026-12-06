# Arm routing ceiling

A per-drug oracle that always picked the best of F0A, A, M instead of F0A,
scored on committed out-of-fold predictions. The gain is clipped at zero per drug because a router
cannot do worse than the baseline it falls back to.

| Split | Oracle gain, mean nAP over 7 drugs | Above the paired bar of 0.016? |
|---|---|---|
| st_grouped_5fold | 0.0150 | no |
| random_5fold | 0.0011 | no |

Only two drugs gain at all on ST-grouped folds, and the mean is below the smallest difference the
same folds can resolve. Choosing between these feature blocks per drug is therefore not a claim this
data can carry, however the choice is made.
