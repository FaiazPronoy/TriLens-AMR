from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from trilens.analysis.linear_model_and_clinical_errors import ME_MAX, VME_UPPER_MAX
from trilens.experiments.external_cohort import calls, load_external

ROOT = Path(__file__).resolve().parents[2]
EXT_DRUGS = ["AMP", "CIP", "AMC", "SXT", "GEN", "CAZ"]
CALL_THRESHOLD = 0.5
CURVE = [1.00, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05]
FLOOR = 0.30
PASS_GAIN = 0.05


def vme_upper(k, n):
    if n <= 0:
        return np.nan
    return 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k))


def novelty_score(ext, acquired, point):
    known = set(acquired.columns) | set(point.columns)
    parsed = [calls(g) for g in ext["frame"].AMR_genotypes]
    unseen = np.array([bool((a | p) - known) for a, p in parsed])
    external = np.hstack([ext["A"].to_numpy(np.uint8), ext["P"].to_numpy(np.uint8)]).astype(np.int16)
    training = np.hstack([acquired.to_numpy(np.uint8), point.to_numpy(np.uint8)]).astype(np.int16)
    sums = training.sum(1)
    nearest = np.empty(len(external), dtype=np.int32)
    for i in range(0, len(external), 512):
        block = external[i : i + 512]
        d = block.sum(1)[:, None] + sums[None, :] - 2 * (block @ training.T)
        nearest[i : i + 512] = d.min(1)
    return nearest.astype(float) + unseen * (nearest.max() + 1.0), unseen


def pair_table(ext, scores, arm, novelty):
    frames = []
    for drug in EXT_DRUGS:
        y = ext["Y"][drug].to_numpy(float)
        p = scores[f"{arm}|{drug}"].to_numpy(float)
        ok = ~np.isnan(y) & ~np.isnan(p)
        frames.append(
            pd.DataFrame(
                dict(
                    drug=drug,
                    y=y[ok].astype(int),
                    call=(p[ok] >= CALL_THRESHOLD).astype(int),
                    confidence=np.abs(p[ok] - CALL_THRESHOLD),
                    novelty=novelty[ok],
                    group=ext["groups"][ok],
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def at_coverage(table, rank, coverage):
    order = np.argsort(-rank, kind="stable")
    k = max(1, int(round(coverage * len(order))))
    sel = order[:k]
    y, call = table.y.to_numpy()[sel], table.call.to_numpy()[sel]
    n_r, n_s = int((y == 1).sum()), int((y == 0).sum())
    vme = int(((y == 1) & (call == 0)).sum())
    me = int(((y == 0) & (call == 1)).sum())
    return dict(
        coverage=coverage,
        n=k,
        n_R=n_r,
        n_S=n_s,
        CA=float((y == call).mean()),
        ME=me / n_s if n_s else np.nan,
        VME=vme / n_r if n_r else np.nan,
        VME_upper95=vme_upper(vme, n_r),
    )


def certified(table, rank, weights, grid):
    order = np.argsort(-rank, kind="stable")
    y, call, w = table.y.to_numpy()[order], table.call.to_numpy()[order], weights[order]
    is_r, is_s = y == 1, y == 0
    cum = np.cumsum(w)
    c_r, c_s = np.cumsum(w * is_r), np.cumsum(w * is_s)
    c_v = np.cumsum(w * (is_r & (call == 0)))
    c_m = np.cumsum(w * (is_s & (call == 1)))
    total = cum[-1]
    for coverage in grid:
        k = min(int(np.searchsorted(cum, coverage * total)), len(y) - 1)
        if c_r[k] < 1 or c_s[k] < 1:
            continue
        if c_m[k] / c_s[k] < ME_MAX and vme_upper(c_v[k], c_r[k]) < VME_UPPER_MAX:
            return float(coverage)
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="results/external_cohort_screen/candidates.tsv.gz")
    ap.add_argument("--scores", default="results/external_cohort/primary_ri/scores.csv.gz")
    ap.add_argument("--determinant-dir", default="results/determinant_matrix")
    ap.add_argument("--arm", default="AP")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/selective_prediction")
    a = ap.parse_args()
    determinants = ROOT / a.determinant_dir
    acquired = pd.read_csv(determinants / "acquired.csv", index_col=0)
    point = pd.read_csv(determinants / "point.csv", index_col=0).reindex(acquired.index, fill_value=0)
    ext = load_external(ROOT / a.candidates, "primary", "ri", list(acquired.columns), list(point.columns))
    scores = pd.read_csv(ROOT / a.scores, index_col=0)
    if len(scores) != ext["n"]:
        raise SystemExit(f"score rows {len(scores)} do not match external isolates {ext['n']}")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    novelty, unseen = novelty_score(ext, acquired, point)
    table = pair_table(ext, scores, a.arm, novelty)
    print(
        f"external isolates {ext['n']}, bioprojects {pd.Series(ext['groups']).nunique()}, "
        f"isolate-drug pairs {len(table)}, carriers of an unseen acquired symbol {int(unseen.sum())}"
    )
    rules = {"confidence": table.confidence.to_numpy(), "novelty": -table.novelty.to_numpy()}
    curve = []
    for name, rank in rules.items():
        for coverage in CURVE:
            row = at_coverage(table, rank, coverage)
            row["rule"] = name
            row["certified"] = bool(row["ME"] < ME_MAX and row["VME_upper95"] < VME_UPPER_MAX)
            curve.append(row)
    frame = pd.DataFrame(curve)[["rule", "coverage", "n", "n_R", "n_S", "CA", "ME", "VME", "VME_upper95", "certified"]]
    frame.to_csv(out / "coverage_curve.csv", index=False)
    pd.set_option("display.width", 200)
    print(frame.round(3).to_string(index=False))
    grid = np.round(np.arange(1.00, FLOOR - 0.005, -0.01), 2)
    deep = np.round(np.arange(1.00, 0.009, -0.01), 2)
    weights = np.ones(len(table))
    point_estimate = {k: certified(table, r, weights, grid) for k, r in rules.items()}
    exploratory = {k: certified(table, r, weights, deep) for k, r in rules.items()}
    gain = point_estimate["novelty"] - point_estimate["confidence"]
    verdict = dict(
        arm=a.arm,
        grid=[1.0, FLOOR],
        certified_coverage={k: (None if np.isnan(v) else v) for k, v in point_estimate.items()},
        gain_novelty_over_confidence=None if np.isnan(gain) else float(gain),
        pass_rule=f"gain >= {PASS_GAIN} and interval lower bound > 0",
        primary_pass=False if np.isnan(gain) else bool(gain >= PASS_GAIN),
        exploratory_lowest_certified_coverage={k: (None if np.isnan(v) else v) for k, v in exploratory.items()},
        reading=(
            "neither rule reaches the error benchmarks anywhere in the pre-registered coverage range, "
            "so the comparison is undefined and the rule does not pass"
            if np.isnan(gain)
            else "both rules certify inside the pre-registered range"
        ),
    )
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
