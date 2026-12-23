"""Re-read the gene-filtered SNP block from a rebuilt matrix, changing only absent calls.

Stage 2 of W19 rebuilds the SNP matrix with absent genotype calls written as a distinct
value. The gene selection, the column order and the positions stay as they are, so only the
values behind them are re-read here. Every cell that carries a call must come back
unchanged, and the module refuses to write anything if one does not.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np


def column_index(pos_filtered, pos_all, X_snp):
    where, twice = {}, {}
    for i, p in enumerate(pos_all):
        if p in where:
            twice.setdefault(p, [where[p]]).append(i)
        where.setdefault(p, i)
    idx = np.array([where.get(p, -1) for p in pos_filtered], dtype=np.int64)
    used = set(pos_filtered.tolist())
    ambiguous = sorted(
        p
        for p, cols in twice.items()
        if p in used and any(not np.array_equal(X_snp[:, cols[0]], X_snp[:, c]) for c in cols[1:])
    )
    return idx, ambiguous


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--snp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    rep: dict = {"src": a.src, "snp": a.snp}

    def done(code, status):
        rep["status"] = status
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return code

    with open(a.src, "rb") as f:
        gf = pickle.load(f)
    if "snp_positions_filtered" not in gf:
        return done(1, "refused: the gene-filtered file has no snp_positions_filtered")
    X_old = np.asarray(gf["X_snp_filtered"])
    pos_f = np.asarray(gf["snp_positions_filtered"]).astype(str)

    with open(a.snp, "rb") as f:
        snp = pickle.load(f)
    missing_value = int(snp.get("config", {}).get("MISSING_VALUE", 0))
    X_snp = snp["X_snp"]
    pos_all = np.asarray(snp["snp_positions"]).astype(str)
    del snp
    rep["missing_value"] = missing_value
    if missing_value == 0:
        return done(1, "refused: the SNP matrix folds absent calls into the reference, nothing to re-encode")
    if X_snp.shape[0] != X_old.shape[0]:
        return done(1, f"refused: {X_snp.shape[0]} rows in the SNP matrix, {X_old.shape[0]} in the gene-filtered file")

    idx, ambiguous = column_index(pos_f, pos_all, X_snp)
    rep["columns_not_found"] = int((idx < 0).sum())
    rep["ambiguous_position_names"] = ambiguous[:20]
    if (idx < 0).any():
        return done(1, "refused: some filtered columns are not in the SNP matrix")
    if ambiguous:
        return done(1, "refused: some filtered columns name more than one, different, column of the SNP matrix")

    X_new = X_snp[:, idx]
    del X_snp
    absent = X_new == missing_value
    called_changed = int(((X_new != X_old) & ~absent).sum())
    was_not_reference = int((absent & (X_old != 0)).sum())
    rep.update(
        shape=list(X_new.shape),
        cells_absent=int(absent.sum()),
        absent_fraction=float(absent.mean()),
        called_cells_changed=called_changed,
        absent_cells_that_were_not_reference=was_not_reference,
    )
    if called_changed:
        return done(1, "refused: a cell that carries a call came back different")
    if was_not_reference:
        return done(1, "refused: a cell written as absent did not hold the reference allele before")

    gf["X_snp_filtered"] = np.ascontiguousarray(X_new)
    gf["missing_value"] = missing_value
    gf["reencode_note"] = (
        f"absent genotype calls re-read as {missing_value} from the rebuilt SNP matrix by "
        f"trilens/data/gene_filtered_reencode.py; every cell carrying a call is unchanged"
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(gf, f, protocol=pickle.HIGHEST_PROTOCOL)
    return done(0, "re-encoded")


if __name__ == "__main__":
    sys.exit(main())
