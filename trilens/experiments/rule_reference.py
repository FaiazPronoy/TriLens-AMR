from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from trilens.experiments.external_cohort import RULES

ROOT = Path(__file__).resolve().parents[2]
AB = ["AMP", "CIP", "AMC", "SXT", "GEN", "CTX", "CAZ"]


def nap(y, s):
    keep = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[keep], s[keep]
    if y.sum() < 2 or (1 - y).sum() < 2:
        return np.nan
    prevalence = y.mean()
    return float((average_precision_score(y, s) - prevalence) / (1 - prevalence))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--determinant-dir", default="results/determinant_matrix_bvbrc")
    ap.add_argument("--folds", default="results/evaluation_folds")
    ap.add_argument("--out", default="results/rule_reference")
    a = ap.parse_args()
    determinants = ROOT / a.determinant_dir
    acquired = pd.read_csv(determinants / "acquired.csv", index_col=0)
    point = pd.read_csv(determinants / "point.csv", index_col=0).reindex(acquired.index, fill_value=0)
    index = [int(i) for i in acquired.index]
    columns = list(acquired.columns) + [c + "|POINT" for c in point.columns]
    carried = np.hstack([acquired.to_numpy(np.uint8), point.to_numpy(np.uint8)])
    labels = pd.read_csv(ROOT / "results" / "data_inventory" / "strain_table.csv").set_index("strain_index")
    spec = json.loads((ROOT / a.folds / "repeat_42.json").read_text())
    tested = {i for fold in spec["folds"] for i in fold}
    scored = np.array([i in tested for i in index])
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for drug in AB:
        relevant = np.array([bool(re.search(RULES[drug], c)) for c in columns])
        call = (carried[:, relevant].sum(axis=1) > 0).astype(float)
        y = labels.loc[index, drug].to_numpy(float)
        y = np.where(scored, y, np.nan)
        rows.append(
            dict(
                drug=drug,
                rule_columns=int(relevant.sum()),
                n=int((~np.isnan(y)).sum()),
                resistant=int(np.nansum(y)),
                called_resistant=int(np.nansum(np.where(np.isnan(y), np.nan, call))),
                nap=nap(y, call),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "rule_reference.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(f"\nmean nAP over {len(AB)} drugs: {table.nap.mean():.4f}")
    (out / "summary.json").write_text(
        json.dumps(dict(mean_nap=float(table.nap.mean()), per_drug=dict(zip(table.drug, table.nap))), indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
