import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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


def bootstrap_delta(frame, drugs, a_col, b_col, rounds=2000, seed=42):
    rng = np.random.default_rng(seed)
    clusters = frame["st"].fillna("unknown").to_numpy()
    unique = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in unique}
    deltas = []
    for _ in range(rounds):
        drawn = rng.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([members[c] for c in drawn])
        sample = frame.iloc[rows]
        per_drug = []
        for drug in drugs:
            part = sample[sample.drug == drug]
            y = part["y"].to_numpy(float)
            if y.size == 0:
                continue
            a, b = nap(y, part[a_col].to_numpy(float)), nap(y, part[b_col].to_numpy(float))
            if not (np.isnan(a) or np.isnan(b)):
                per_drug.append(a - b)
        if per_drug:
            deltas.append(float(np.mean(per_drug)))
    if not deltas:
        return dict(rounds=0, ci_low=float("nan"), ci_high=float("nan"))
    return dict(
        rounds=len(deltas),
        ci_low=float(np.percentile(deltas, 2.5)),
        ci_high=float(np.percentile(deltas, 97.5)),
    )


def fit_l1(calls, labels, train_idx, test_idx, drugs, min_carriers=5, c=1.0):
    index = [int(i) for i in calls.index]
    position = {s: i for i, s in enumerate(index)}
    X = calls.to_numpy(np.float64)
    train_rows = np.array([position[s] for s in train_idx if s in position])
    test_rows = np.array([position[s] for s in test_idx if s in position])
    out = {}
    for drug in drugs:
        y = labels[drug].reindex(index).to_numpy(float)
        tr = train_rows[~np.isnan(y[train_rows])] if train_rows.size else train_rows
        scores = pd.Series(np.nan, index=[index[i] for i in test_rows], dtype=float)
        if tr.size < 50 or np.unique(y[tr]).size < 2:
            out[drug] = scores
            continue
        carriers = X[tr].sum(0)
        use = np.flatnonzero(carriers >= min_carriers)
        if use.size == 0:
            out[drug] = scores
            continue
        model = LogisticRegression(penalty="l1", C=c, solver="liblinear", max_iter=2000)
        model.fit(X[tr][:, use], y[tr])
        scores[:] = model.predict_proba(X[test_rows][:, use])[:, 1]
        out[drug] = scores
    return pd.DataFrame(out)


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

    st = labels["st"]
    long = []
    for drug in AB:
        shared = stack.index.intersection(rule.index).intersection(l1.index)
        part = pd.DataFrame(
            {
                "y": labels[drug].reindex(shared),
                "stack": stack[drug].reindex(shared),
                "rule": rule[drug].reindex(shared),
                "st": st.reindex(shared),
            }
        ).dropna(subset=["y", "stack", "rule"])
        part["drug"] = drug
        long.append(part)
    interval = bootstrap_delta(pd.concat(long), AB, "stack", "rule")

    covered = set(int(i) for i in rule.index)
    inside = [i for i in stack.index if i in covered]
    outside = [i for i in stack.index if i not in covered]
    split_rows = []
    for name, idx in (("covered", inside), ("outside", outside)):
        for drug in AB:
            y = labels[drug].reindex(idx)
            s_ = stack[drug].reindex(idx)
            frame = pd.DataFrame({"y": y, "s": s_}).dropna()
            split_rows.append(
                dict(
                    population=name,
                    drug=drug,
                    n=int(len(frame)),
                    resistant=int(frame["y"].sum()),
                    stack_nap=nap(frame["y"].to_numpy(float), frame["s"].to_numpy(float)),
                )
            )
    split = pd.DataFrame(split_rows)

    outside_rows = []
    for drug in AB:
        y = labels[drug].reindex(outside)
        frame = pd.DataFrame({"y": y, "stack": stack[drug].reindex(outside), "l1": l1[drug].reindex(outside)})
        frame = frame.dropna(subset=["y", "stack"])
        y_arr = frame["y"].to_numpy(float)
        l1_vals = frame["l1"].to_numpy(float)
        distinct = int(np.unique(l1_vals[~np.isnan(l1_vals)]).size)
        outside_rows.append(
            dict(
                drug=drug,
                n=int(len(frame)),
                resistant=int(y_arr.sum()),
                stack_nap=nap(y_arr, frame["stack"].to_numpy(float)),
                l1_distinct_scores=distinct,
                l1_nap=nap(y_arr, l1_vals) if distinct > 1 else float("nan"),
                rule_nap=float("nan"),
            )
        )
    outside_table = pd.DataFrame(outside_rows)

    with np.load(stack_path, allow_pickle=True) as d:
        train_idx = [int(i) for i in d["train_indices"]]
    wide = find("results/determinant_matrix_bvbrc")
    acquired = pd.read_csv(find(a.determinant_dir) / "acquired.csv", index_col=0)
    point = pd.read_csv(find(a.determinant_dir) / "point.csv", index_col=0).reindex(acquired.index, fill_value=0)
    same_db = pd.concat([acquired, point], axis=1)
    refit = fit_l1(same_db, labels, train_idx, list(stack.index), AB)
    parity_rows = []
    for drug in AB:
        shared = stack.index.intersection(rule.index).intersection(refit.index)
        frame = pd.DataFrame({"y": labels[drug].reindex(shared), "s": refit[drug].reindex(shared)}).dropna()
        parity_rows.append(
            dict(
                drug=drug,
                n=int(len(frame)),
                resistant=int(frame["y"].sum()),
                l1_same_db_nap=nap(frame["y"].to_numpy(float), frame["s"].to_numpy(float)),
            )
        )
    parity = pd.DataFrame(parity_rows)

    scorable = set(int(i) for i in same_db.index)
    can = [i for i in stack.index if i in scorable]
    cannot = [i for i in stack.index if i not in scorable]
    whole_rows = []
    for drug in AB:
        y_can = labels[drug].reindex(can)
        f_can = pd.DataFrame({"y": y_can, "stack": stack[drug].reindex(can),
                              "l1": refit[drug].reindex(can)}).dropna()
        y_not = labels[drug].reindex(cannot)
        f_not = pd.DataFrame({"y": y_not, "stack": stack[drug].reindex(cannot)}).dropna()
        all_idx = list(stack.index)
        y_all = labels[drug].reindex(all_idx)
        s_all = stack[drug].reindex(all_idx)
        l_all = refit[drug].reindex(all_idx)
        f_all = pd.DataFrame({"y": y_all, "stack": s_all, "l1": l_all}).dropna(subset=["y", "stack"])
        filled = f_all["l1"].fillna(f_all["y"].mean())
        whole_rows.append(
            dict(
                drug=drug,
                n_scorable=int(len(f_can)),
                n_unscorable=int(len(f_not)),
                stack_scorable=nap(f_can["y"].to_numpy(float), f_can["stack"].to_numpy(float)),
                l1_scorable=nap(f_can["y"].to_numpy(float), f_can["l1"].to_numpy(float)),
                stack_unscorable=nap(f_not["y"].to_numpy(float), f_not["stack"].to_numpy(float)),
                n_all=int(len(f_all)),
                stack_all=nap(f_all["y"].to_numpy(float), f_all["stack"].to_numpy(float)),
                l1_all_filled=nap(f_all["y"].to_numpy(float), filled.to_numpy(float)),
            )
        )
    whole = pd.DataFrame(whole_rows)

    wide_index = set(int(i) for i in pd.read_csv(wide / "acquired.csv", index_col=0).index)
    missed = [i for i in stack.index if i not in scorable]
    missed_rows = []
    for drug in AB:
        y = labels[drug].reindex(missed)
        f = pd.DataFrame({"y": y, "stack": stack[drug].reindex(missed),
                          "l1": refit[drug].reindex(missed)}).dropna(subset=["y", "stack"])
        r = int(f["y"].sum())
        l1_vals = f["l1"].to_numpy(float)
        missed_rows.append(
            dict(
                drug=drug,
                n=int(len(f)),
                resistant=r,
                meets_floor=bool(r >= 25),
                stack_nap=nap(f["y"].to_numpy(float), f["stack"].to_numpy(float)) if r >= 25 else float("nan"),
                l1_distinct=int(np.unique(l1_vals[~np.isnan(l1_vals)]).size),
                l1_nap=float("nan"),
            )
        )
    missed_table = pd.DataFrame(missed_rows)
    in_wide = sum(1 for i in missed if i in wide_index)

    wide_acq = pd.read_csv(wide / "acquired.csv", index_col=0)
    wide_pt = pd.read_csv(wide / "point.csv", index_col=0).reindex(wide_acq.index, fill_value=0)
    wide_calls = pd.concat([wide_acq, wide_pt], axis=1)
    wide_refit = fit_l1(wide_calls, labels, train_idx, list(stack.index), AB)
    wide_rows, wide_long = [], []
    for drug in AB:
        idx = list(stack.index)
        frame = pd.DataFrame(
            {
                "y": labels[drug].reindex(idx),
                "stack": stack[drug].reindex(idx),
                "sparse": wide_refit[drug].reindex(idx),
                "st": labels["st"].reindex(idx),
            }
        ).dropna(subset=["y", "stack"])
        unscored = int(frame["sparse"].isna().sum())
        scored = frame.dropna(subset=["sparse"])
        r = int(scored["y"].sum())
        wide_rows.append(
            dict(
                drug=drug,
                n=int(len(scored)),
                resistant=r,
                unscored=unscored,
                meets_floor=bool(r >= 25),
                stack_nap=(
                    nap(scored["y"].to_numpy(float), scored["stack"].to_numpy(float))
                    if r >= 25
                    else float("nan")
                ),
                sparse_nap=(
                    nap(scored["y"].to_numpy(float), scored["sparse"].to_numpy(float))
                    if r >= 25
                    else float("nan")
                ),
            )
        )
        if r >= 25:
            part = scored.copy()
            part["drug"] = drug
            wide_long.append(part)
    wide_table = pd.DataFrame(wide_rows)
    floor_drugs = [r["drug"] for r in wide_rows if r["meets_floor"]]
    wide_interval = bootstrap_delta(pd.concat(wide_long), floor_drugs, "stack", "sparse")
    wide_delta = float(wide_table.stack_nap.mean() - wide_table.sparse_nap.mean())
    if wide_interval["ci_low"] > 0:
        wide_reading = "the stack is better on the whole holdout"
    elif wide_interval["ci_high"] < 0:
        wide_reading = "the sparse model is better on the whole holdout"
    else:
        wide_reading = "neither is better on the whole holdout"
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "published_baselines.csv", index=False)
    split.to_csv(out / "stack_covered_vs_outside.csv", index=False)
    outside_table.to_csv(out / "arms_outside_coverage.csv", index=False)
    parity.to_csv(out / "l1_same_database.csv", index=False)
    whole.to_csv(out / "whole_holdout.csv", index=False)
    missed_table.to_csv(out / "narrow_catalogue_misses.csv", index=False)
    wide_table.to_csv(out / "wide_catalogue_whole_holdout.csv", index=False)
    means = {c: float(table[c].mean()) for c in ("stack_nap", "rule_nap", "l1_nap")}
    verdict = dict(
        population="lineage holdout test strains that every arm scores",
        strains=int(table.n.max()),
        mean=means,
        best=max(means, key=means.get),
        per_drug={r["drug"]: {k: r[k] for k in ("n", "resistant", "stack_nap", "rule_nap", "l1_nap")} for r in rows},
        stack_minus_rule=dict(
            delta=means["stack_nap"] - means["rule_nap"],
            **interval,
            passes=bool(
                means["stack_nap"] - means["rule_nap"] >= 0.05 and interval["ci_low"] > 0
            ),
        ),
        stack_by_coverage={
            name: float(split[split.population == name].stack_nap.mean()) for name in ("covered", "outside")
        },
        outside_coverage=dict(
            strains=int(outside_table.n.max()),
            stack_nap=float(outside_table.stack_nap.mean()),
            l1_nap=float(outside_table.l1_nap.mean()),
            l1_distinct_scores=int(outside_table.l1_distinct_scores.max()),
            rule="cannot score: every strain without a call is predicted susceptible",
        ),
        l1_same_database=float(parity.l1_same_db_nap.mean()),
        whole_holdout=dict(
            primary_scorable=dict(
                strains=int(whole.n_scorable.max()),
                stack=float(whole.stack_scorable.mean()),
                l1=float(whole.l1_scorable.mean()),
            ),
            primary_unscorable=dict(
                strains=int(whole.n_unscorable.max()),
                stack=float(whole.stack_unscorable.mean()),
                l1="no feature vector, not scored",
            ),
            secondary_prevalence_filled=dict(
                strains=int(whole.n_all.max()),
                stack=float(whole.stack_all.mean()),
                l1=float(whole.l1_all_filled.mean()),
                note="the sparse model is given the population prevalence where it is blind, "
                "which under nAP credits it with 0 there; this encodes a fallback policy",
            ),
        ),
        narrow_catalogue_misses=dict(
            strains=int(missed_table.n.max()),
            drugs_meeting_floor=int(missed_table.meets_floor.sum()),
            answerable=bool(missed_table.meets_floor.any()),
            stack=float(missed_table.stack_nap.mean()),
            l1="no feature vector on strains the narrow catalogue misses",
            also_in_the_wide_catalogue=int(in_wide),
            absent_from_both=int(len(missed) - in_wide),
        ),
        wide_catalogue_whole_holdout=dict(
            drugs_meeting_floor=len(floor_drugs),
            strains=int(wide_table.n.max()),
            unscored=int(wide_table.unscored.max()),
            stack=float(wide_table.stack_nap.mean()),
            sparse=float(wide_table.sparse_nap.mean()),
            delta=wide_delta,
            **wide_interval,
            reading=wide_reading,
        ),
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
    print()
    print("A. stack minus rule")
    print(f"   delta {verdict['stack_minus_rule']['delta']:.4f}  "
          f"95% CI [{interval['ci_low']:.4f}, {interval['ci_high']:.4f}]  "
          f"rounds {interval['rounds']}  passes {verdict['stack_minus_rule']['passes']}")
    print()
    print("B. the stack on each population")
    print(split.to_string(index=False))
    print(f"   mean covered {verdict['stack_by_coverage']['covered']:.4f}   "
          f"mean outside {verdict['stack_by_coverage']['outside']:.4f}")
    print()
    print("C. arms outside catalogue coverage")
    print(outside_table.to_string(index=False))
    print()
    print("D. the sparse model on the rule's own database")
    print(parity.to_string(index=False))
    print(f"   mean {verdict['l1_same_database']:.4f}  against {means['l1_nap']:.4f} on the larger database")
    print()
    print("E. the whole holdout")
    print(whole.to_string(index=False))
    w = verdict["whole_holdout"]
    print(f"   (i)  scorable   n={w['primary_scorable']['strains']}  "
          f"stack {w['primary_scorable']['stack']:.4f}  sparse {w['primary_scorable']['l1']:.4f}")
    print(f"        unscorable n={w['primary_unscorable']['strains']}  "
          f"stack {w['primary_unscorable']['stack']:.4f}  sparse not scored")
    print(f"   (ii) prevalence-filled, whole holdout  n={w['secondary_prevalence_filled']['strains']}  "
          f"stack {w['secondary_prevalence_filled']['stack']:.4f}  "
          f"sparse {w['secondary_prevalence_filled']['l1']:.4f}")
    print()
    print("F. strains the narrow catalogue misses")
    print(missed_table.to_string(index=False))
    m = verdict["narrow_catalogue_misses"]
    print(f"   drugs meeting the 25-resistant floor: {m['drugs_meeting_floor']} of 7   "
          f"answerable {m['answerable']}")
    print(f"   of these strains, {m['also_in_the_wide_catalogue']} are in the wide catalogue "
          f"and {m['absent_from_both']} are in neither")
    print()
    print("G. the wide-catalogue sparse model against the stack, whole holdout")
    print(wide_table.to_string(index=False))
    g = verdict["wide_catalogue_whole_holdout"]
    print(f"   drugs meeting the floor {g['drugs_meeting_floor']} of 7   "
          f"strains {g['strains']}   unscored {g['unscored']}")
    print(f"   stack {g['stack']:.4f}   sparse {g['sparse']:.4f}   delta {g['delta']:.4f}")
    print(f"   95% CI [{g['ci_low']:.4f}, {g['ci_high']:.4f}]  rounds {g['rounds']}")
    print(f"   reading: {g['reading']}")


if __name__ == "__main__":
    main()
