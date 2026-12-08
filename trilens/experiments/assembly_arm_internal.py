from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from trilens.experiments.l1_calls_baseline import AB, nap

ROOT = Path(__file__).resolve().parents[2]
ASM = ["Size", "Contigs", "Contig.N50"]


def fit_fold(X, y, train, test):
    model = HistGradientBoostingClassifier(random_state=0)
    model.fit(X[train], y[train])
    return model.predict_proba(X[test])[:, 1]


def run(X, labels, index, folds, always_train, drugs):
    scores = {}
    for drug in drugs:
        y_all = labels.loc[index, drug].to_numpy(float)
        out = np.full(len(index), np.nan)
        for fold in folds:
            test_ids = set(fold)
            test = np.array([i in test_ids for i in index])
            train = (~test) & ~np.isnan(y_all)
            if always_train is not None:
                train |= np.array([i in always_train for i in index]) & ~np.isnan(y_all)
            train &= ~test
            if train.sum() < 50 or np.unique(y_all[train]).size < 2:
                continue
            out[test] = fit_fold(X, y_all, train, test)
        scores[drug] = out
    return pd.DataFrame(scores, index=index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="results/evaluation_folds")
    ap.add_argument("--drugs", default=",".join(AB))
    ap.add_argument("--out", default="results/assembly_arm_internal")
    a = ap.parse_args()

    inv = ROOT / "results" / "data_inventory"
    cov = pd.read_csv(inv / "covariates.csv").set_index("strain_index")
    labels = pd.read_csv(inv / "strain_table.csv").set_index("strain_index")
    index = [int(i) for i in cov.index]
    X = cov.loc[index, ASM].astype(float).to_numpy()
    drugs = a.drugs.split(",")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted((ROOT / a.folds).glob("repeat_*.json")):
        spec = json.loads(path.read_text())
        scores = run(X, labels, index, spec["folds"], set(spec["always_train_strains"]), drugs)
        for drug in drugs:
            rows.append(
                dict(
                    run=path.stem,
                    drug=drug,
                    nap=nap(labels.loc[index, drug].to_numpy(float), scores[drug].to_numpy()),
                )
            )
        print(f"{path.stem}: done")

    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    wide = table.pivot_table(index="run", columns="drug", values="nap")[drugs]
    wide["mean"] = wide.mean(axis=1)
    print(wide.round(4).to_string())
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                features=ASM,
                model="HistGradientBoostingClassifier(random_state=0)",
                matches="the M arm of external_cohort, so the internal and external sides are comparable",
                drugs=drugs,
                per_run_mean={r: float(v) for r, v in wide["mean"].items()},
                mean_over_runs=float(wide["mean"].mean()),
                per_drug_mean={d: float(wide[d].mean()) for d in drugs},
            ),
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
