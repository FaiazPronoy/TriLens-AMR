from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
AB = ["AMP", "CIP", "AMC", "SXT", "GEN", "CTX", "CAZ"]
TARGETS = ["AMC", "GEN", "CTX", "CAZ"]
MIN_CARRIERS = 5
GATES = np.round(np.arange(0.0, 1.01, 0.1), 2)
DEFAULT_CONFIG = dict(max_iter=200, learning_rate=0.06, max_depth=4)
GRID = [
    dict(max_iter=200, learning_rate=0.06, max_depth=4),
    dict(max_iter=300, learning_rate=0.06, max_depth=3),
    dict(max_iter=400, learning_rate=0.03, max_depth=4),
    dict(max_iter=150, learning_rate=0.10, max_depth=3),
    dict(max_iter=200, learning_rate=0.06, max_depth=None, min_samples_leaf=40),
    dict(max_iter=300, learning_rate=0.03, max_depth=6, l2_regularization=1.0),
]
INNER_FOLDS = 4
PA_MIN, PA_MAX = 0.01, 0.99
IRT_ALLELES = ["blaTEM-30", "blaTEM-33", "blaTEM-39", "blaTEM-40"]
PORIN = ("ompC_", "ompF_")
EFFLUX = ("acrR_", "marR_", "soxR_", "soxS_")
SVD_COMPONENTS = 64


def family(symbol):
    s = re.sub(r"-(?:[IVX]+[a-z]?(?:-[a-z]+\d*)?|\d+)$", "", symbol)
    return re.sub(r"(?<=[A-Za-z])\d+$", "", s)


def nap(y, s):
    keep = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[keep], s[keep]
    if y.sum() < 2 or (1 - y).sum() < 2:
        return np.nan
    prevalence = y.mean()
    return float((average_precision_score(y, s) - prevalence) / (1 - prevalence))


def backoff_features(acquired, point):
    blocks = [acquired.to_numpy(np.float64), point.to_numpy(np.float64)]
    names = list(acquired.columns) + list(point.columns)
    groups = {}
    for i, c in enumerate(acquired.columns):
        groups.setdefault("fam:" + family(c), []).append(i)
    offset = acquired.shape[1]
    for i, c in enumerate(point.columns):
        groups.setdefault("gene:" + c.split("_")[0], []).append(offset + i)
    raw = np.hstack(blocks)
    extra = np.column_stack([raw[:, idx].max(axis=1) for idx in groups.values()])
    counts = np.column_stack([blocks[0].sum(axis=1), blocks[1].sum(axis=1), (blocks[0].sum(axis=1) > 0).astype(float)])
    return np.hstack([extra, counts]), list(groups) + ["n_acquired", "n_point", "any_acquired"], names


def load_pan_genome():
    import pickle

    with open(ROOT / "data" / "processed" / "arcadia_v2_gene_presence_absence.pkl", "rb") as handle:
        store = pickle.load(handle)
    rule = str(store.get("encoding_rule", ""))
    if not rule.startswith("present = (allele letter"):
        raise SystemExit(f"unexpected presence/absence encoding: {rule[:60]}")
    return np.asarray(store["X_pa"]), np.asarray(store["matched_mask"])


def reduce_pan_genome(pa, train):
    prevalence = pa[train].mean(axis=0)
    use = np.flatnonzero((prevalence >= PA_MIN) & (prevalence <= PA_MAX))
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=0)
    svd.fit(pa[train][:, use].astype(np.float32))
    return svd.transform(pa[:, use].astype(np.float32))


def mechanism_features(acquired, point):
    acq, pnt = acquired.columns, point.columns
    A, P = acquired.to_numpy(np.uint8), point.to_numpy(np.uint8)
    tem = A[:, [i for i, c in enumerate(acq) if c.startswith("blaTEM")]].max(axis=1)
    c32 = P[:, list(pnt).index("blaTEMp_C32T")] if "blaTEMp_C32T" in pnt else np.zeros(len(A), np.uint8)
    g162 = P[:, list(pnt).index("blaTEMp_G162T")] if "blaTEMp_G162T" in pnt else np.zeros(len(A), np.uint8)
    promoter = np.where(
        (tem == 0) & (c32 + g162 == 0),
        0,
        np.where(tem == 0, 5, np.where((c32 > 0) & (g162 > 0), 4, np.where(c32 > 0, 2, np.where(g162 > 0, 3, 1)))),
    )
    levels = np.arange(6)
    promoter_oh = (promoter[:, None] == levels[None, :]).astype(np.float64)
    ampc_cols = [i for i, c in enumerate(pnt) if c.startswith("ampC_")]
    ampc_code = np.zeros(len(A), np.int64)
    for bit, i in enumerate(ampc_cols):
        ampc_code |= (P[:, i] > 0).astype(np.int64) << bit
    ampc_oh = np.column_stack([(ampc_code == v).astype(np.float64) for v in range(1 << len(ampc_cols))])
    irt = (
        A[:, [i for i, c in enumerate(acq) if c in IRT_ALLELES]].max(axis=1)
        if any(c in IRT_ALLELES for c in acq)
        else np.zeros(len(A), np.uint8)
    )
    oxa1 = A[:, list(acq).index("blaOXA-1")] if "blaOXA-1" in acq else np.zeros(len(A), np.uint8)
    porin = P[:, [i for i, c in enumerate(pnt) if c.startswith(PORIN)]].max(axis=1)
    efflux = P[:, [i for i, c in enumerate(pnt) if c.startswith(EFFLUX)]].max(axis=1)
    block = np.hstack([promoter_oh, ampc_oh, np.column_stack([irt, oxa1, porin, efflux]).astype(np.float64)])
    names = (
        [f"tem_promoter_{v}" for v in levels]
        + [f"ampc_pattern_{v}" for v in range(1 << len(ampc_cols))]
        + ["irt", "blaOXA-1", "porin_loss", "efflux_regulator"]
    )
    return block, names


def inner_folds(strain_ids, st, k):
    types = pd.Series(st, index=strain_ids).dropna()
    uniq = types.unique()
    rng = np.random.default_rng(0)
    rng.shuffle(uniq)
    bucket = {t: i % k for i, t in enumerate(uniq)}
    return np.array([bucket.get(types.get(i, None), 0) for i in strain_ids])


def fit_l1(X, y, train, test):
    use = np.flatnonzero(X[train].sum(0) >= MIN_CARRIERS)
    model = LogisticRegression(penalty="l1", C=1.0, solver="liblinear", max_iter=2000)
    model.fit(X[train][:, use], y[train])
    return model.decision_function(X[train][:, use]), model.decision_function(X[test][:, use])


def fit_correction(F, y, train, test, config=None):
    model = HistGradientBoostingClassifier(random_state=0, **(config or DEFAULT_CONFIG))
    model.fit(F[train], y[train])
    return model.decision_function(F[train]), model.decision_function(F[test])


def choose_gate(F, X, y, train, inner, configs):
    splits, offsets, truth = [], [], []
    for k in np.unique(inner):
        it = inner == k
        tr = train.copy()
        tr[np.flatnonzero(train)[it]] = False
        te = np.zeros(len(y), bool)
        te[np.flatnonzero(train)[it]] = True
        if np.unique(y[tr]).size < 2 or te.sum() == 0:
            continue
        _, off_te = fit_l1(X, y, tr, te)
        splits.append((tr, te))
        offsets.append(off_te)
        truth.append(y[te])
    if not splits:
        return 0.0, DEFAULT_CONFIG
    off = np.concatenate(offsets)
    label = np.concatenate(truth)
    best = (-np.inf, 0.0, DEFAULT_CONFIG)
    for config in configs:
        cor = np.concatenate([fit_correction(F, y, tr, te, config)[1] for tr, te in splits])
        for g in GATES:
            score = nap(label, off + g * cor)
            if score > best[0]:
                best = (score, float(g), config)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--determinant-dir", default="results/determinant_matrix_bvbrc")
    ap.add_argument("--folds", default="results/evaluation_folds")
    ap.add_argument("--repeats", default="42")
    ap.add_argument("--holdout-split", default="")
    ap.add_argument("--drugs", default=",".join(TARGETS))
    ap.add_argument("--pan-genome", action="store_true")
    ap.add_argument("--mechanism", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--out", default="results/residual_model")
    a = ap.parse_args()
    determinants = ROOT / a.determinant_dir
    acquired = pd.read_csv(determinants / "acquired.csv", index_col=0)
    point = pd.read_csv(determinants / "point.csv", index_col=0).reindex(acquired.index, fill_value=0)
    index = [int(i) for i in acquired.index]
    X = np.hstack([acquired.to_numpy(np.float64), point.to_numpy(np.float64)])
    F, feature_names, _ = backoff_features(acquired, point)
    mechanism_names = []
    if a.mechanism:
        block, mechanism_names = mechanism_features(acquired, point)
        keep = np.flatnonzero(block.sum(axis=0) >= MIN_CARRIERS)
        F = np.hstack([F, block[:, keep]])
        mechanism_names = [mechanism_names[i] for i in keep]
        feature_names = feature_names + mechanism_names
    table = pd.read_csv(ROOT / "results" / "data_inventory" / "strain_table.csv", dtype={"st": str})
    labels = table.set_index("strain_index")
    st = labels.loc[index, "st"].to_numpy(object)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pa = None
    if a.pan_genome:
        matrix, matched = load_pan_genome()
        pa = matrix[np.array(index)]
        print(f"pan-genome {pa.shape}, profiled strains {int(matched[np.array(index)].sum())}")
    print(f"strains {len(index)}, call columns {X.shape[1]}, correction features {F.shape[1]}")
    if mechanism_names:
        print(f"  mechanism features kept: {', '.join(mechanism_names)}")

    configs = GRID if a.tune else [DEFAULT_CONFIG]
    print(f"correction configurations searched per fold: {len(configs)}")
    rows, gates = [], {}
    if a.holdout_split:
        split = json.loads((ROOT / a.holdout_split).read_text())
        runs = [
            (
                "holdout",
                [[int(i) for i in split["test_idx"]]],
                set(int(i) for i in split["train_idx"]) | set(int(i) for i in split["val_idx"]),
            )
        ]
    else:
        runs = []
        for repeat in a.repeats.split(","):
            spec = json.loads((ROOT / a.folds / f"repeat_{repeat}.json").read_text())
            runs.append((repeat, spec["folds"], set(spec["always_train_strains"])))
    for repeat, fold_list, always in runs:
        spec = dict(folds=fold_list)
        drugs = a.drugs.split(",")
        base = {d: np.full(len(index), np.nan) for d in drugs}
        full = {d: np.full(len(index), np.nan) for d in drugs}
        for f_i, fold in enumerate(spec["folds"]):
            test_ids = set(fold)
            te = np.array([i in test_ids for i in index])
            in_always = np.array([i in always for i in index])
            features = F
            if pa is not None:
                train_any = ((~te) | in_always) & ~te
                features = np.hstack([F, reduce_pan_genome(pa, train_any)])
                print(f"  repeat {repeat} fold {f_i}: pan-genome reduced")
            for drug in drugs:
                y = labels.loc[index, drug].to_numpy(float)
                tr = (~te) & ~np.isnan(y)
                tr |= in_always & ~np.isnan(y)
                tr &= ~te
                if tr.sum() < 50 or np.unique(y[tr]).size < 2:
                    continue
                inner = inner_folds([index[i] for i in np.flatnonzero(tr)], st[tr], INNER_FOLDS)
                g, config = choose_gate(features, X, y, tr, inner, configs)
                gates[f"{repeat}|{drug}|{f_i}"] = dict(gate=g, config=config)
                _, off = fit_l1(X, y, tr, te)
                _, cor = fit_correction(features, y, tr, te, config)
                base[drug][te] = off
                full[drug][te] = off + g * cor
        pd.DataFrame(
            {f"L1_calls|{d}": base[d] for d in drugs} | {f"residual|{d}": full[d] for d in drugs}, index=index
        ).to_csv(out / f"scores_repeat_{repeat}.csv.gz")
        for drug in drugs:
            y = labels.loc[index, drug].to_numpy(float)
            rows.append(dict(repeat=repeat, drug=drug, arm="L1_calls", nap=nap(y, base[drug])))
            rows.append(dict(repeat=repeat, drug=drug, arm="residual", nap=nap(y, full[drug])))
            print(f"  repeat {repeat} {drug}: L1 {rows[-2]['nap']:.4f}  residual {rows[-1]['nap']:.4f}")
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "metrics.csv", index=False)
    (out / "gates.json").write_text(json.dumps(gates, indent=1), encoding="utf-8")
    wide = frame.pivot_table(index=["repeat", "drug"], columns="arm", values="nap")
    wide["delta"] = wide.residual - wide.L1_calls
    print()
    print(wide.round(4).to_string())
    print(f"\nmean delta over {a.drugs}: {wide.delta.mean():+.4f}")
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                mean_delta=float(wide.delta.mean()),
                per_drug=wide.delta.groupby("drug").mean().to_dict(),
            ),
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
