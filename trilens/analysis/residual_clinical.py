from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ["AMC", "GEN", "CTX", "CAZ"]
ME_TARGET = 0.03
ARMS = ["L1_calls", "residual"]


def at_matched_me(y, score, target):
    order = np.argsort(-score, kind="stable")
    y_sorted = y[order]
    susceptible = (y_sorted == 0).astype(int)
    resistant = (y_sorted == 1).astype(int)
    n_s, n_r = susceptible.sum(), resistant.sum()
    if n_s == 0 or n_r == 0:
        return np.nan, np.nan, np.nan
    called_s = np.cumsum(susceptible)
    called_r = np.cumsum(resistant)
    me = called_s / n_s
    allowed = np.flatnonzero(me <= target)
    if allowed.size == 0:
        return np.nan, np.nan, np.nan
    k = allowed[-1]
    return float(1 - called_r[k] / n_r), float(me[k]), float(score[order][k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", default="results/residual_model_mech")
    ap.add_argument("--repeats", default="42,123,456,789,1011")
    ap.add_argument("--drugs", default=",".join(TARGETS))
    ap.add_argument("--me-target", type=float, default=ME_TARGET)
    ap.add_argument("--out", default="results/residual_clinical")
    a = ap.parse_args()
    labels = pd.read_csv(ROOT / "results" / "data_inventory" / "strain_table.csv").set_index("strain_index")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for repeat in a.repeats.split(","):
        scores = pd.read_csv(ROOT / a.scores_dir / f"scores_repeat_{repeat}.csv.gz", index_col=0)
        index = [int(i) for i in scores.index]
        for drug in a.drugs.split(","):
            y_all = labels.loc[index, drug].to_numpy(float)
            record = dict(repeat=repeat, drug=drug)
            for arm in ARMS:
                s = scores[f"{arm}|{drug}"].to_numpy(float)
                keep = ~np.isnan(y_all) & ~np.isnan(s)
                vme, me, _ = at_matched_me(y_all[keep], s[keep], a.me_target)
                record[f"VME_{arm}"] = vme
                record[f"ME_{arm}"] = me
                record["n_R"] = int(np.nansum(y_all[keep]))
            record["VME_change"] = record["VME_residual"] - record["VME_L1_calls"]
            rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(out / "residual_clinical.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    per_drug = table.groupby("drug")[["VME_L1_calls", "VME_residual", "VME_change"]].mean()
    print()
    print(per_drug.round(4).to_string())
    wins = table.groupby("drug").VME_change.apply(lambda v: int((v < 0).sum()))
    verdict = dict(
        me_target=a.me_target,
        per_drug_mean={k: {c: float(v[c]) for c in v.index} for k, v in per_drug.iterrows()},
        repeats_with_fewer_vme={k: int(v) for k, v in wins.items()},
        mean_vme_change=float(table.VME_change.mean()),
        rule="fewer very major errors at a matched major error rate, in four of five repeats",
        drugs_passing=[d for d, v in wins.items() if v >= 4],
    )
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print()
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
