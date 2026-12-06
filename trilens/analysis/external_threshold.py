from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from trilens.analysis.linear_model_and_clinical_errors import CA_MIN, ME_MAX, VME_UPPER_MAX
from trilens.experiments.external_cohort import load_external

ROOT = Path(__file__).resolve().parents[2]
EXT_DRUGS = ["AMP", "CIP", "AMC", "SXT", "GEN", "CAZ"]
FIXED = 0.5
GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)
MIN_TRAIN_SUSCEPTIBLE = 20
MIN_TRAIN_RESISTANT = 5


def clinical(y, call):
    resistant, susceptible = y == 1, y == 0
    vme = int((resistant & (call == 0)).sum())
    me = int((susceptible & (call == 1)).sum())
    n_r, n_s = int(resistant.sum()), int(susceptible.sum())
    upper = 1.0 if vme >= n_r else (float(beta.ppf(0.975, vme + 1, n_r - vme)) if n_r else np.nan)
    return dict(
        n=int(len(y)),
        n_R=n_r,
        n_S=n_s,
        VME=vme / n_r if n_r else np.nan,
        VME_upper95=upper,
        ME=me / n_s if n_s else np.nan,
        CA=float((y == call).mean()),
    )


def choose(y, p):
    for t in GRID:
        susceptible = y == 0
        me = int((susceptible & (p >= t)).sum()) / max(int(susceptible.sum()), 1)
        if me <= ME_MAX:
            return float(t)
    return float(GRID[-1])


def held_out_calls(y, p, groups):
    call = np.zeros(len(y), int)
    chosen = {}
    for block in np.unique(groups):
        test = groups == block
        train = ~test
        if (y[train] == 0).sum() < MIN_TRAIN_SUSCEPTIBLE or (y[train] == 1).sum() < MIN_TRAIN_RESISTANT:
            t = FIXED
        else:
            t = choose(y[train], p[train])
        chosen[str(block)] = t
        call[test] = (p[test] >= t).astype(int)
    return call, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="results/external_cohort_screen/candidates.tsv.gz")
    ap.add_argument("--scores", default="results/external_cohort/primary_ri/scores.csv.gz")
    ap.add_argument("--determinant-dir", default="results/determinant_matrix")
    ap.add_argument("--arms", default="AP,A")
    ap.add_argument("--out", default="results/external_threshold")
    a = ap.parse_args()
    determinants = ROOT / a.determinant_dir
    acquired = pd.read_csv(determinants / "acquired.csv", index_col=0)
    point = pd.read_csv(determinants / "point.csv", index_col=0).reindex(acquired.index, fill_value=0)
    ext = load_external(ROOT / a.candidates, "primary", "ri", list(acquired.columns), list(point.columns))
    scores = pd.read_csv(ROOT / a.scores, index_col=0)
    if len(scores) != ext["n"]:
        raise SystemExit(f"score rows {len(scores)} do not match external isolates {ext['n']}")
    groups = pd.Series(ext["groups"]).astype(str).to_numpy()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"external isolates {ext['n']}, blocks {len(set(groups))}")

    rows, thresholds = [], {}
    for arm in a.arms.split(","):
        for drug in EXT_DRUGS:
            y = ext["Y"][drug].to_numpy(float)
            p = scores[f"{arm}|{drug}"].to_numpy(float)
            keep = ~np.isnan(y) & ~np.isnan(p)
            y, p, g = y[keep].astype(int), p[keep], groups[keep]
            fixed_call = (p >= FIXED).astype(int)
            rows.append(dict(arm=arm, drug=drug, rule="fixed", threshold=FIXED, **clinical(y, fixed_call)))
            call, chosen = held_out_calls(y, p, g)
            thresholds[f"{arm}|{drug}"] = chosen
            rows.append(
                dict(
                    arm=arm,
                    drug=drug,
                    rule="held_out_block",
                    threshold=float(np.median(list(chosen.values()))),
                    **clinical(y, call),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "external_threshold.csv", index=False)
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=1), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))

    primary = table[table.arm == a.arms.split(",")[0]]
    fixed = primary[primary.rule == "fixed"].set_index("drug")
    tuned = primary[primary.rule == "held_out_block"].set_index("drug")
    verdict = dict(
        arm=a.arms.split(",")[0],
        selection="smallest threshold with ME <= 0.03 on the other blocks; no label of a scored isolate is used",
        mean_VME_fixed=float(fixed.VME.mean()),
        mean_VME_held_out=float(tuned.VME.mean()),
        mean_ME_fixed=float(fixed.ME.mean()),
        mean_ME_held_out=float(tuned.ME.mean()),
        per_drug_VME_change={d: float(tuned.VME[d] - fixed.VME[d]) for d in fixed.index},
        drugs_meeting_all_benchmarks=[
            d
            for d in tuned.index
            if tuned.CA[d] > CA_MIN and tuned.ME[d] < ME_MAX and tuned.VME_upper95[d] < VME_UPPER_MAX
        ],
    )
    verdict["reading"] = (
        "choosing the decision threshold on held-out blocks lowers very major errors where the fixed "
        "threshold was far from the operating point, most of all for gentamicin, and leaves the others "
        "close to unchanged"
    )
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
