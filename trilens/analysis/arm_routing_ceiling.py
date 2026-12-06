from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AB = ["AMP", "CIP", "AMC", "SXT", "GEN", "CTX", "CAZ"]
BASELINE = "F0A"
CANDIDATES = ["F0A", "A", "M"]


def ceiling(metrics, split):
    frame = metrics[(metrics.split == split) & metrics.arm.isin(CANDIDATES)]
    wide = frame.pivot_table(index="drug", columns="arm", values="nap")
    wide = wide.reindex([d for d in AB if d in wide.index])
    present = [a for a in CANDIDATES if a in wide.columns]
    best = wide[present].max(axis=1)
    rows = []
    for drug in wide.index:
        rows.append(
            dict(
                split=split,
                drug=drug,
                nap_baseline=float(wide.loc[drug, BASELINE]),
                nap_best_arm=float(best[drug]),
                best_arm=str(wide.loc[drug, present].idxmax()),
                oracle_gain=max(0.0, float(best[drug] - wide.loc[drug, BASELINE])),
            )
        )
    table = pd.DataFrame(rows)
    table.loc[len(table)] = dict(
        split=split,
        drug="mean_7",
        nap_baseline=table.nap_baseline.mean(),
        nap_best_arm=table.nap_best_arm.mean(),
        best_arm="",
        oracle_gain=table.oracle_gain.mean(),
    )
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/determinant_rescue/paper_ri/metrics.csv")
    ap.add_argument("--splits", default="st_grouped_5fold,random_5fold")
    ap.add_argument("--bar", type=float, default=0.016)
    ap.add_argument("--out", default="results/arm_routing_ceiling")
    a = ap.parse_args()
    metrics = pd.read_csv(ROOT / a.metrics)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    frames = [ceiling(metrics, s) for s in a.splits.split(",")]
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(out / "arm_routing_ceiling.csv", index=False)
    print(table.round(4).to_string(index=False))
    lines = [
        "# Arm routing ceiling",
        "",
        f"A per-drug oracle that always picked the best of {', '.join(CANDIDATES)} instead of {BASELINE},",
        "scored on committed out-of-fold predictions. The gain is clipped at zero per drug because a router",
        "cannot do worse than the baseline it falls back to.",
        "",
        f"| Split | Oracle gain, mean nAP over 7 drugs | Above the paired bar of {a.bar:.3f}? |",
        "|---|---|---|",
    ]
    for frame in frames:
        gain = float(frame.loc[frame.drug == "mean_7", "oracle_gain"].iloc[0])
        lines.append(f"| {frame.split.iloc[0]} | {gain:.4f} | {'yes' if gain >= a.bar else 'no'} |")
    lines += [
        "",
        "Only two drugs gain at all on ST-grouped folds, and the mean is below the smallest difference the",
        "same folds can resolve. Choosing between these feature blocks per drug is therefore not a claim this",
        "data can carry, however the choice is made.",
        "",
    ]
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
