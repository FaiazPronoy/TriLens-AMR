from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

SMALL_GAP = ["AMP", "CIP", "SXT"]
LARGE_GAP = ["AMC", "GEN", "CTX", "CAZ"]


def run(split_comparison, holdout_metrics, out_path):
    sc = pd.read_csv(split_comparison).set_index("antibiotic")
    hm = pd.read_csv(holdout_metrics).set_index("antibiotic")
    drugs = SMALL_GAP + LARGE_GAP
    t = pd.DataFrame(index=drugs)
    t["group"] = ["small"] * len(SMALL_GAP) + ["large"] * len(LARGE_GAP)
    t["pr_auc_random"] = sc.loc[drugs, "random_split_full_stack"]
    t["pr_auc_holdout"] = sc.loc[drugs, "mlst_lineage_holdout"]
    t["gap"] = t["pr_auc_random"] - t["pr_auc_holdout"]
    t["n_test"] = hm.loc[drugs, "n_test"]
    t["prevalence_pct"] = hm.loc[drugs, "prevalence_pct"]
    t["n_resistant"] = (t["n_test"] * t["prevalence_pct"] / 100).round().astype(int)
    rc = spearmanr(t["gap"], t["n_resistant"])
    rp = spearmanr(t["gap"], t["prevalence_pct"])
    res = {
        "n_drugs": len(drugs),
        "spearman_gap_vs_n_resistant": {"rho": float(rc.statistic), "p": float(rc.pvalue)},
        "spearman_gap_vs_prevalence": {"rho": float(rp.statistic), "p": float(rp.pvalue)},
        "table": t.round(4).reset_index().rename(columns={"index": "antibiotic"}).to_dict("records"),
    }
    Path(out_path).mkdir(parents=True, exist_ok=True)
    (Path(out_path) / "gap_vs_resistant_count.json").write_text(json.dumps(res, indent=1))
    t.round(4).to_csv(Path(out_path) / "gap_vs_resistant_count.csv")
    print(t.round(4).to_string())
    print()
    print("gap vs n_resistant   rho %.4f  p %.4f" % (rc.statistic, rc.pvalue))
    print("gap vs prevalence    rho %.4f  p %.4f" % (rp.statistic, rp.pvalue))
    return res


def main():
    ap = argparse.ArgumentParser(description="Does the count of resistant strains order the per-drug gap?")
    ap.add_argument("--split-comparison", required=True)
    ap.add_argument("--holdout-metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.split_comparison, a.holdout_metrics, a.out)


if __name__ == "__main__":
    main()
