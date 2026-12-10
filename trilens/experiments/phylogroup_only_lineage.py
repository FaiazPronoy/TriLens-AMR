import csv
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT = str(Path(__file__).resolve().parents[2])
OUT = os.path.join(ROOT, "results/phylogroup_only_lineage")
DRUGS = ["AMP", "CIP", "AMC", "SXT", "GEN", "CTX", "CAZ"]
LABELLED = {"1.0", "0.0", "1", "0"}
POS = {"1.0", "1"}


def main():
    with open(os.path.join(ROOT, "results/data_inventory/strain_table.csv")) as fh:
        rows = {int(r["strain_index"]): r for r in csv.DictReader(fh)}
    with open(os.path.join(ROOT, "results/lineage_holdout_split/split.json")) as fh:
        split = json.load(fh)

    train_idx = list(split["train_idx"]) + list(split["val_idx"])
    test_idx = list(split["test_idx"])
    groups = sorted({rows[i]["phylogroup"] for i in rows})
    enc = OneHotEncoder(categories=[groups], handle_unknown="ignore", sparse_output=False)
    enc.fit(np.array([[g] for g in groups]))

    def design(idx):
        return enc.transform(np.array([[rows[i]["phylogroup"]] for i in idx]))

    out = []
    for drug in DRUGS:
        tr = [i for i in train_idx if rows[i][drug] in LABELLED]
        te = [i for i in test_idx if rows[i][drug] in LABELLED]
        ytr = np.array([1 if rows[i][drug] in POS else 0 for i in tr])
        yte = np.array([1 if rows[i][drug] in POS else 0 for i in te])
        if ytr.sum() == 0 or yte.sum() == 0:
            continue
        xtr, xte = design(tr), design(te)
        lr = LogisticRegression(max_iter=2000, random_state=0).fit(xtr, ytr)
        xg = XGBClassifier(random_state=0, eval_metric="logloss", n_estimators=200,
                           max_depth=3, learning_rate=0.1, verbosity=0).fit(xtr, ytr)
        out.append(dict(
            antibiotic=drug, n_train=len(tr), n_test=len(te), n_pos_test=int(yte.sum()),
            prevalence_test=round(float(yte.mean()), 4),
            logreg_pr_auc=float(average_precision_score(yte, lr.predict_proba(xte)[:, 1])),
            xgboost_pr_auc=float(average_precision_score(yte, xg.predict_proba(xte)[:, 1])),
        ))

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "phylogroup_only_lineage_results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    mean_lr = sum(r["logreg_pr_auc"] for r in out) / len(out)
    mean_xg = sum(r["xgboost_pr_auc"] for r in out) / len(out)
    lines = ["# Phylogroup-Only Baseline, Lineage Holdout - Experiment Summary", "",
             "Features: `phylogroup_onehot` only (%d groups), lineage holdout split, seed=0." % len(groups),
             "Pre-registered as W18 before these numbers were computed.", "",
             "| Antibiotic | n_test | n_pos_test | prevalence | LogReg PR-AUC | XGBoost PR-AUC |",
             "|---|---|---|---|---|---|"]
    for r in out:
        lines.append("| %s | %d | %d | %.4f | %.4f | %.4f |" % (
            r["antibiotic"], r["n_test"], r["n_pos_test"], r["prevalence_test"],
            r["logreg_pr_auc"], r["xgboost_pr_auc"]))
    lines += ["", "Mean PR-AUC: LogReg %.4f, XGBoost %.4f." % (mean_lr, mean_xg), ""]
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(lines))

    for ln in lines:
        print(ln)


if __name__ == "__main__":
    main()
