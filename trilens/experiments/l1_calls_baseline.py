from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
AB = ["AMP", "CIP", "AMC", "SXT", "GEN", "CTX", "CAZ"]
MIN_CARRIERS = 5
C = 1.0


def nap(y, s):
    keep = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[keep], s[keep]
    if y.sum() < 2 or (1 - y).sum() < 2:
        return np.nan
    prevalence = y.mean()
    return float((average_precision_score(y, s) - prevalence) / (1 - prevalence))


def fit_fold(X, y, train, test):
    carriers = X[train].sum(0)
    use = np.flatnonzero(carriers >= MIN_CARRIERS)
    if use.size == 0:
        return np.full(test.sum(), np.nan)
    model = LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=2000)
    model.fit(X[train][:, use], y[train])
    return model.predict_proba(X[test][:, use])[:, 1]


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


def load_calls(determinant_dir, block):
    acquired = pd.read_csv(determinant_dir / "acquired.csv", index_col=0)
    if block == "acquired":
        return acquired
    point = pd.read_csv(determinant_dir / "point.csv", index_col=0).reindex(acquired.index, fill_value=0)
    return pd.concat([acquired, point], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--determinant-dir", default="results/determinant_matrix_bvbrc")
    ap.add_argument("--block", choices=["acquired", "all"], default="all")
    ap.add_argument("--folds", default="results/evaluation_folds")
    ap.add_argument("--legacy-split", default="")
    ap.add_argument("--drugs", default=",".join(AB))
    ap.add_argument("--out", default="results/l1_calls_baseline")
    a = ap.parse_args()
    calls = load_calls(ROOT / a.determinant_dir, a.block)
    index = [int(i) for i in calls.index]
    X = calls.to_numpy(np.float64)
    labels = pd.read_csv(ROOT / "results" / "data_inventory" / "strain_table.csv").set_index("strain_index")
    drugs = a.drugs.split(",")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    if a.legacy_split:
        spec = json.loads((ROOT / a.legacy_split).read_text())
        runs.append(("legacy", spec["folds"], None))
    else:
        for path in sorted((ROOT / a.folds).glob("repeat_*.json")):
            spec = json.loads(path.read_text())
            runs.append((path.stem, spec["folds"], set(spec["always_train_strains"])))

    rows = []
    for name, folds, always in runs:
        scores = run(X, labels, index, folds, always, drugs)
        scores.to_csv(out / f"scores_{name}.csv.gz")
        for drug in drugs:
            rows.append(
                dict(run=name, drug=drug, nap=nap(labels.loc[index, drug].to_numpy(float), scores[drug].to_numpy()))
            )
        print(f"{name}: done")
    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    wide = table.pivot_table(index="run", columns="drug", values="nap")[drugs]
    wide["mean"] = wide.mean(axis=1)
    print(wide.round(4).to_string())
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                determinant_dir=a.determinant_dir,
                block=a.block,
                drugs=drugs,
                per_run_mean={r: float(v) for r, v in wide["mean"].items()},
                mean_over_runs=float(wide["mean"].mean()),
                sd_over_runs=float(wide["mean"].std(ddof=1)) if len(wide) > 1 else 0.0,
            ),
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
