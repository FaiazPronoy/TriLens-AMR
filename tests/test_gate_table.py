import numpy as np
import pytest

from trilens.experiments.gate_table import LENSES, gate_table

DRUGS = ["AMP", "CIP", "AMC", "SXT", "GEN", "CTX", "CAZ"]


def _softmax_gate(n_strains, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_strains, len(DRUGS), len(LENSES)))
    e = np.exp(raw - raw.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def test_mean_is_taken_over_the_strain_axis():
    gate = np.zeros((4, len(DRUGS), len(LENSES)))
    gate[:, 0, 0] = [0.0, 0.2, 0.4, 0.6]
    frame = gate_table(gate, DRUGS)
    assert frame.loc[0, "antibiotic"] == "AMP"
    assert frame.loc[0, "Lens A"] == pytest.approx(0.3)
    assert frame.loc[0, "n_strains"] == 4


def test_rows_keep_the_antibiotic_order():
    frame = gate_table(_softmax_gate(16), DRUGS)
    assert list(frame["antibiotic"]) == DRUGS


def test_softmax_rows_sum_to_one():
    frame = gate_table(_softmax_gate(32), DRUGS)
    assert frame["row_sum"].to_numpy() == pytest.approx(np.ones(len(DRUGS)))


def test_refuses_a_two_dimensional_tensor():
    with pytest.raises(ValueError, match="3-D"):
        gate_table(np.zeros((len(DRUGS), len(LENSES))), DRUGS)


def test_refuses_a_wrong_antibiotic_count():
    with pytest.raises(ValueError, match="antibiotics"):
        gate_table(np.zeros((8, 3, len(LENSES))), DRUGS)


def test_refuses_a_wrong_lens_count():
    with pytest.raises(ValueError, match="lenses"):
        gate_table(np.zeros((8, len(DRUGS), 4)), DRUGS)
