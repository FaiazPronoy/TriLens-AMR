from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 123, 456, 789, 1011]
N_FOLDS = 5


def assign(sequence_types, sizes, seed):
    order = np.array(sequence_types, dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    folds = [[] for _ in range(N_FOLDS)]
    counts = [0] * N_FOLDS
    for st in order:
        k = int(np.argmin(counts))
        folds[k].append(st)
        counts[k] += sizes[st]
    return folds, counts


def build(table, called, seed):
    typed = table[table.strain_index.isin(called) & table.st.notna()]
    untyped = table[table.strain_index.isin(called) & table.st.isna()]
    sizes = typed.groupby("st").size().to_dict()
    groups, counts = assign(sorted(sizes), sizes, seed)
    by_st = typed.groupby("st").strain_index.apply(list).to_dict()
    folds = [sorted(i for st in g for i in by_st[st]) for g in groups]
    seen = [i for f in folds for i in f]
    if len(seen) != len(set(seen)) or len(seen) != len(typed):
        raise SystemExit(f"fold membership is not a partition: {len(seen)} against {len(typed)}")
    for a in range(N_FOLDS):
        for b in range(a + 1, N_FOLDS):
            if set(groups[a]) & set(groups[b]):
                raise SystemExit(f"a sequence type appears in folds {a} and {b} of seed {seed}")
    return dict(
        seed=seed,
        n_folds=N_FOLDS,
        tested_strains=len(typed),
        always_train_strains=sorted(int(i) for i in untyped.strain_index),
        fold_strain_counts=[len(f) for f in folds],
        fold_sequence_type_counts=[len(g) for g in groups],
        folds=[[int(i) for i in f] for f in folds],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--determinant-dir", default="results/determinant_matrix_bvbrc")
    ap.add_argument("--out", default="results/evaluation_folds")
    a = ap.parse_args()
    table = pd.read_csv(ROOT / "results" / "data_inventory" / "strain_table.csv", dtype={"st": str})
    acquired = pd.read_csv(ROOT / a.determinant_dir / "acquired.csv", index_col=0)
    called = set(int(i) for i in acquired.index)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for seed in SEEDS:
        spec = build(table, called, seed)
        (out / f"repeat_{seed}.json").write_text(json.dumps(spec), encoding="utf-8")
        summary.append(
            dict(
                seed=seed,
                tested=spec["tested_strains"],
                always_train=len(spec["always_train_strains"]),
                smallest_fold=min(spec["fold_strain_counts"]),
                largest_fold=max(spec["fold_strain_counts"]),
                sequence_types=sum(spec["fold_sequence_type_counts"]),
            )
        )
    frame = pd.DataFrame(summary)
    frame.to_csv(out / "summary.csv", index=False)
    print(frame.to_string(index=False))
    tested = set()
    for seed in SEEDS:
        spec = json.loads((out / f"repeat_{seed}.json").read_text())
        tested.update(int(i) for fold in spec["folds"] for i in fold)
    note = dict(
        called_strains=len(called),
        tested_strains=len(tested),
        always_train_strains=int(frame.always_train.iloc[0]),
        seeds=SEEDS,
        note=(
            "the pre-registration states 6,487 tested strains, which is 6,962 minus the 475 without a "
            "sequence type; it does not subtract the one strain excluded by P1, so the number realised "
            "here is one lower"
        ),
        balancing=(
            "sequence types are walked in the order the seed shuffles them and each is added to the "
            "smallest fold so far. Ordering them largest first instead, which is the usual way to "
            "balance greedily, packs the folds to within a few strains of each other but leaves the "
            "five repeats 82 percent identical, because the sizes decide almost everything and the "
            "seed only breaks ties. Repeats that agree that closely carry no information beyond one "
            "partition, so the shuffled order is kept and the wider spread in fold sizes is the price"
        ),
    )
    (out / "population.json").write_text(json.dumps(note, indent=1), encoding="utf-8")
    print(json.dumps(note, indent=1))


if __name__ == "__main__":
    main()
