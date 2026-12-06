from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from trilens.determinants import determinant_matrix as dm
from trilens.experiments.external_cohort import RULES

ROOT = Path(__file__).resolve().parents[2]
AB = ["AMP", "CIP", "AMC", "SXT", "GEN", "CTX", "CAZ"]
RARE_MIN = 5


def symbols_per_strain(rows, index):
    out = {}
    for strain, genotypes in zip(rows.strain_index, rows.AMR_genotypes):
        if strain not in index:
            continue
        found = set()
        for token in dm.tokens(genotypes):
            gene, _, suffix = token.partition("=")
            if suffix == "POINT":
                found.add(gene + "|POINT")
            elif suffix == "":
                found.add(gene)
            elif suffix not in dm.NOT_COUNTED:
                raise SystemExit(f"unexpected determinant suffix: {suffix}")
        out[strain] = found
    return out


def symbols_from_matrix(acquired, point):
    columns = list(acquired.columns) + [c + "|POINT" for c in point.columns]
    carried = np.hstack([acquired.to_numpy(np.uint8), point.to_numpy(np.uint8)])
    return {int(i): {columns[j] for j in np.flatnonzero(row)} for i, row in zip(acquired.index, carried)}


def fold_labels(split):
    folds = np.full(split["n_strains"], -1)
    for k, members in enumerate(split["folds"]):
        folds[np.asarray(members, int)] = k
    return folds


def gate(symbols, folds, labels, strains, pool, drug):
    pattern = RULES[drug]
    relevant = {i: {s for s in symbols[i] if re.search(pattern, s)} for i in strains}
    y = labels.loc[strains, drug]
    resistant = strains[(y == 1).to_numpy()]
    blind, rare, silent, blind_symbols = 0, 0, 0, {}
    for k in range(int(folds.max()) + 1):
        counts = {}
        for i in (i for i in pool if folds[i] != k):
            for s in symbols[i]:
                counts[s] = counts.get(s, 0) + 1
        for i in (i for i in resistant if folds[i] == k):
            carried = relevant[i]
            if not carried:
                silent += 1
                continue
            if all(counts.get(s, 0) == 0 for s in carried):
                blind += 1
                for s in carried:
                    blind_symbols[s] = blind_symbols.get(s, 0) + 1
            if all(counts.get(s, 0) < RARE_MIN for s in carried):
                rare += 1
    n = len(resistant)
    return dict(
        drug=drug,
        n_labelled=int(y.notna().sum()),
        resistant=n,
        blind=blind,
        blind_share=round(blind / n, 4) if n else np.nan,
        blind_rare=rare,
        blind_rare_share=round(rare / n, 4) if n else np.nan,
        no_rule_symbol=silent,
        no_rule_share=round(silent / n, 4) if n else np.nan,
        top_blind_symbols=json.dumps(dict(sorted(blind_symbols.items(), key=lambda kv: -kv[1])[:8])),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--determinant-dir", default="results/determinant_matrix")
    ap.add_argument("--split", default="results/fold_splits/st_grouped_5fold.json")
    ap.add_argument("--threshold", type=float, default=0.03)
    ap.add_argument("--from-matrix", action="store_true")
    ap.add_argument("--out", default="results/vocabulary_gate")
    a = ap.parse_args()
    inventory = ROOT / "results" / "data_inventory"
    determinants = ROOT / a.determinant_dir
    acquired = pd.read_csv(determinants / "acquired.csv", index_col=0)
    index = set(int(i) for i in acquired.index)
    if a.from_matrix:
        point = pd.read_csv(determinants / "point.csv", index_col=0).reindex(acquired.index, fill_value=0)
        symbols = symbols_from_matrix(acquired, point)
    else:
        coverage = json.loads((determinants / "coverage.json").read_text())
        rows = pd.read_csv(inventory / "pd_amr_joined.tsv.gz", sep="\t", dtype=str)
        rows["strain_index"] = rows.strain_index.astype(int)
        rows = rows[rows.amrfinder_version.eq(dm.SOFTWARE)]
        if coverage["database"] != "all":
            rows = rows[rows.refgene_db_version.eq(coverage["database"])]
        rows = rows[rows.strain_index.isin(index)]
        if not rows.strain_index.is_unique or len(rows) != len(acquired):
            raise SystemExit(f"determinant rows do not match the matrix: {len(rows)} against {len(acquired)}")
        symbols = symbols_per_strain(rows, index)
    split = json.loads((ROOT / a.split).read_text())
    folds = fold_labels(split)
    labels = pd.read_csv(inventory / "strain_table.csv").set_index("strain_index")
    pool = np.array(sorted(index))
    strains = pool[folds[pool] >= 0]
    print(f"strains with a determinant table {len(acquired)}, of which scored on these folds {len(strains)}")
    table = pd.DataFrame([gate(symbols, folds, labels, strains, pool, d) for d in AB])
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "vocabulary_gate.csv", index=False)
    print(table.drop(columns="top_blind_symbols").to_string(index=False))
    above = table.blind_share >= a.threshold
    verdict = dict(
        threshold=a.threshold,
        drugs_above_threshold=table.drug[above].tolist(),
        max_blind_share=float(table.blind_share.max()),
        max_no_rule_share=float(table.no_rule_share.max()),
        reading=(
            "a back-off over determinant symbols can reach a measurable share of resistant strains"
            if above.any()
            else "no drug has enough resistant strains whose determinants are unseen in training for a "
            "symbol-level back-off to matter"
        ),
    )
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
