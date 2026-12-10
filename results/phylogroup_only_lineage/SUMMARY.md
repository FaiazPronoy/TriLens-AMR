# Phylogroup-Only Baseline, Lineage Holdout - Experiment Summary

Features: `phylogroup_onehot` only (8 groups), lineage holdout split, seed=0.
Pre-registered as W18 before these numbers were computed.

| Antibiotic | n_test | n_pos_test | prevalence | LogReg PR-AUC | XGBoost PR-AUC |
|---|---|---|---|---|---|
| AMP | 701 | 300 | 0.4280 | 0.4215 | 0.4221 |
| CIP | 913 | 132 | 0.1446 | 0.3221 | 0.3221 |
| AMC | 540 | 145 | 0.2685 | 0.2718 | 0.2724 |
| SXT | 517 | 142 | 0.2747 | 0.3055 | 0.3055 |
| GEN | 914 | 38 | 0.0416 | 0.0519 | 0.0519 |
| CTX | 808 | 71 | 0.0879 | 0.1636 | 0.1636 |
| CAZ | 912 | 43 | 0.0471 | 0.0592 | 0.0592 |

Mean PR-AUC: LogReg 0.2279, XGBoost 0.2281.
