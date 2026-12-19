"""Per-drug mixture-of-experts gate weights, averaged over the test strains.

Reads the gate tensor saved by the stacked model and writes one row per
antibiotic with the mean weight given to each of the three lenses. The tensor is
(strains, antibiotics, lenses); the lens axis is the last one, in the order the
model returns them (A, B, C).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from trilens.data.strain_metadata import AB_NAMES

ROOT = Path(__file__).resolve().parents[2]
LENSES = ["Lens A", "Lens B", "Lens C"]


def results_roots() -> list[Path]:
    roots = [ROOT / "results"]
    env = os.environ.get("TRILENS_REPO_RESULTS")
    if env:
        roots.insert(0, Path(env))
    return roots


def find_gate_npz(explicit: str | None = None) -> Path:
    """Locate gate_weights_test.npz, preferring the random-split run."""
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"gate tensor not found at {p}")
        return p
    preferred = ("trilens_stack_random", "trilens_stack_lineage")
    for root in results_roots():
        for name in preferred:
            p = root / name / "gate_weights_test.npz"
            if p.is_file():
                return p
        hits = sorted(root.glob("*/gate_weights_test.npz"))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        "gate_weights_test.npz not found. It is written by "
        "step11_train_trilens_stack; run that step first or set "
        "TRILENS_REPO_RESULTS to a results directory that holds it."
    )


def gate_table(gate: np.ndarray, drugs: list[str]) -> pd.DataFrame:
    """Mean gate weight per antibiotic and lens.

    `gate` must be (strains, antibiotics, lenses). Raises on any other shape
    rather than guessing which axis is which.
    """
    if gate.ndim != 3:
        raise ValueError(f"expected a 3-D gate tensor, got shape {gate.shape}")
    n_strains, n_drugs, n_lenses = gate.shape
    if n_drugs != len(drugs):
        raise ValueError(
            f"gate tensor has {n_drugs} antibiotics, expected {len(drugs)} {drugs}"
        )
    if n_lenses != len(LENSES):
        raise ValueError(f"gate tensor has {n_lenses} lenses, expected {len(LENSES)}")
    mean = gate.mean(axis=0)
    frame = pd.DataFrame(mean, index=drugs, columns=LENSES)
    frame.index.name = "antibiotic"
    frame["row_sum"] = frame[LENSES].sum(axis=1)
    frame["n_strains"] = n_strains
    return frame.reset_index()


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", default=None, help="path to gate_weights_test.npz")
    ap.add_argument("--out", default=None, help="output directory")
    args = ap.parse_args(argv)

    path = find_gate_npz(args.gate)
    with np.load(str(path)) as z:
        if "gate" not in z.files:
            raise KeyError(f"{path} has no 'gate' array; found {z.files}")
        gate = np.asarray(z["gate"], dtype=float)
    print(f"gate tensor: {path}  shape={gate.shape}")

    frame = gate_table(gate, list(AB_NAMES))
    out_dir = Path(args.out) if args.out else results_roots()[0] / "gate_table"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "gate_weights_table.csv"
    frame.to_csv(csv_path, index=False, encoding="utf-8")

    with pd.option_context("display.width", 120):
        print(frame.round(4).to_string(index=False))
    (out_dir / "source.json").write_text(
        json.dumps(
            {"gate_tensor": str(path), "shape": list(gate.shape), "lens_order": LENSES},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
