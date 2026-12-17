import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from trilens.experiments.external_cohort import RULES
from trilens.utils.provenance import write as write_provenance

ROOT = Path(__file__).resolve().parents[2]
AB = ["AMP", "CIP", "AMC", "SXT", "GEN", "CTX", "CAZ"]


def find(rel):
    for base in (ROOT, os.environ.get("TRILENS_REPO_RESULTS", "").removesuffix("/results") or None):
        if base is None:
            continue
        p = Path(base) / rel
        if p.exists():
            return p
    return ROOT / rel


def nap(y, s):
    p = y.mean()
    if y.sum() < 2 or (1 - y).sum() < 2:
        return float("nan")
    return float((average_precision_score(y, s) - p) / (1 - p))


def load_stack(path):
    with np.load(path, allow_pickle=True) as d:
        names = [str(x) for x in d["antibiotic_names"]]
        return pd.DataFrame(d["test_ens_probs"], index=[int(i) for i in d["test_indices"]], columns=names)


def load_rule(determinant_dir):
    acquired = pd.read_csv(determinant_dir / "acquired.csv", index_col=0)
    point = pd.read_csv(determinant_dir / "point.csv", index_col=0).reindex(acquired.index, fill_value=0)
    columns = list(acquired.columns) + [c + "|POINT" for c in point.columns]
    carried = np.hstack([acquired.to_numpy(np.uint8), point.to_numpy(np.uint8)])
    index = [int(i) for i in acquired.index]
    calls = {}
    for drug in AB:
        relevant = np.array([bool(re.search(RULES[drug], c)) for c in columns])
        calls[drug] = (carried[:, relevant].sum(axis=1) > 0).astype(float)
    return pd.DataFrame(calls, index=index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="results/trilens_stack_lineage/predictions_saved.npz")
    ap.add_argument("--determinant-dir", default="results/determinant_matrix")
    ap.add_argument("--l1-scores", default="results/l1_calls_baseline/scores_repeat_42.csv.gz")
    ap.add_argument("--out", default="results/published_baselines")
    a = ap.parse_args()

    stack_path = find(a.stack)
    if not stack_path.is_file():
        raise SystemExit(
            f"{a.stack} is missing. It is written by the lineage stack and is not committed, so this "
            "runs where that stage ran."
        )
    stack = load_stack(stack_path)
    rule = load_rule(find(a.determinant_dir))
    l1 = pd.read_csv(find(a.l1_scores), index_col=0)
    l1.index = [int(i) for i in l1.index]
    labels = pd.read_csv(find("results/data_inventory/strain_table.csv")).set_index("strain_index")

    rows = []
    for drug in AB:
        y_all = labels[drug]
        shared = stack.index.intersection(rule.index).intersection(l1.index)
        frame = pd.DataFrame(
            {
                "y": y_all.reindex(shared),
                "stack": stack[drug].reindex(shared),
                "rule": rule[drug].reindex(shared),
                "l1": l1[drug].reindex(shared),
            }
        ).dropna()
        y = frame["y"].to_numpy(float)
        rows.append(
            dict(
                drug=drug,
                n=int(len(frame)),
                resistant=int(y.sum()),
                prevalence=float(y.mean()) if len(y) else float("nan"),
                stack_nap=nap(y, frame["stack"].to_numpy(float)),
                rule_nap=nap(y, frame["rule"].to_numpy(float)),
                l1_nap=nap(y, frame["l1"].to_numpy(float)),
            )
        )

    table = pd.DataFrame(rows)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "published_baselines.csv", index=False)
    means = {c: float(table[c].mean()) for c in ("stack_nap", "rule_nap", "l1_nap")}
    verdict = dict(
        population="lineage holdout test strains that every arm scores",
        strains=int(table.n.max()),
        mean=means,
        best=max(means, key=means.get),
        per_drug={r["drug"]: {k: r[k] for k in ("n", "resistant", "stack_nap", "rule_nap", "l1_nap")} for r in rows},
    )
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf-8")
    write_provenance(
        out,
        inputs=[stack_path, find(a.determinant_dir) / "acquired.csv", find(a.l1_scores)],
        extra={"split": "lineage holdout", "arms": ["full stack", "determinant rule", "L1 on determinant calls"]},
    )
    print(table.to_string(index=False))
    print()
    for k, v in means.items():
        print(f"mean {k:10s} {v:.4f}")


if __name__ == "__main__":
    main()
