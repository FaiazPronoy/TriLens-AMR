import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "trilens" / "data" / "gene_filtered_reencode.py"

POSITIONS = ["g1:1:A>T", "g1:2:C>G", "g2:5:G>A"]


def write(tmp_path, X_old, X_snp, missing_value, pos_filtered=None, pos_all=None):
    src = tmp_path / "gene_filtered.pkl"
    snp = tmp_path / "snp.pkl"
    with open(src, "wb") as f:
        pickle.dump(
            {
                "X_snp_filtered": np.asarray(X_old, dtype=np.int8),
                "snp_positions_filtered": np.array(pos_filtered or POSITIONS),
                "gene_to_range": {"g1": (0, 2), "g2": (2, 3)},
            },
            f,
        )
    with open(snp, "wb") as f:
        pickle.dump(
            {
                "X_snp": np.asarray(X_snp, dtype=np.int8),
                "snp_positions": np.array(pos_all or POSITIONS),
                "config": {"MISSING_VALUE": missing_value},
            },
            f,
        )
    return src, snp


def run(tmp_path, src, snp):
    out, report = tmp_path / "out.pkl", tmp_path / "report.json"
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--src", str(src), "--snp", str(snp), "--out", str(out), "--report", str(report)],
        capture_output=True,
        text=True,
    )
    return r.returncode, json.loads(report.read_text()), out


def test_absent_calls_are_written_and_called_cells_are_untouched(tmp_path):
    X_old = [[0, 1, 2], [1, 0, 0]]
    X_snp = [[-1, 1, 2], [1, 0, -1]]
    code, rep, out = run(tmp_path, *write(tmp_path, X_old, X_snp, -1))
    assert code == 0 and rep["status"] == "re-encoded"
    assert rep["cells_absent"] == 2
    assert rep["called_cells_changed"] == 0
    with open(out, "rb") as f:
        got = pickle.load(f)["X_snp_filtered"]
    assert got.tolist() == X_snp
    assert got[got != -1].tolist() == np.asarray(X_old)[got != -1].tolist()


def test_a_matrix_that_folds_absent_calls_is_refused(tmp_path):
    code, rep, _ = run(tmp_path, *write(tmp_path, [[0, 1, 2]], [[0, 1, 2]], 0))
    assert code == 1 and "nothing to re-encode" in rep["status"]


def test_a_changed_call_is_refused(tmp_path):
    code, rep, _ = run(tmp_path, *write(tmp_path, [[0, 1, 2]], [[0, 3, 2]], -1))
    assert code == 1 and rep["called_cells_changed"] == 1
    assert "carries a call came back different" in rep["status"]


def test_an_absent_cell_that_held_a_variant_is_refused(tmp_path):
    code, rep, _ = run(tmp_path, *write(tmp_path, [[0, 1, 2]], [[0, -1, 2]], -1))
    assert code == 1 and rep["absent_cells_that_were_not_reference"] == 1
    assert "did not hold the reference allele" in rep["status"]


def test_a_filtered_column_missing_from_the_matrix_is_refused(tmp_path):
    src, snp = write(tmp_path, [[0, 1, 2]], [[0, 1]], -1, pos_all=["g1:1:A>T", "g1:2:C>G"])
    code, rep, _ = run(tmp_path, src, snp)
    assert code == 1 and rep["columns_not_found"] == 1
