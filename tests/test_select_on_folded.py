"""The W19 stage 2 column selection must match the study's, and only the model may
see the absent calls.

An absent genotype call is written as -1 in the stage 2 matrix. chi2 refuses a
negative value outright, and the variance filter that runs before it would also
read a different column. With TRILENS_SELECT_ON_FOLDED=1 both run on max(X, 0),
which is the matrix the study selected on, so the selected columns are the same.
"""

import os

import numpy as np
import pytest

from trilens.experiments.classical_stack import (
    _chi2_chunked,
    _select_on_folded,
    _variance_chunked,
)


@pytest.fixture
def pair():
    """A study matrix and the same matrix with some reference calls marked absent."""
    rng = np.random.default_rng(0)
    folded = rng.integers(0, 4, size=(40, 12)).astype(np.int8)
    reencoded = folded.copy()
    absent = (folded == 0) & (rng.random(folded.shape) < 0.5)
    reencoded[absent] = -1
    y = rng.integers(0, 2, size=40)
    return folded, reencoded, y, absent


def test_the_switch_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv("TRILENS_SELECT_ON_FOLDED", raising=False)
    assert _select_on_folded() is False
    monkeypatch.setenv("TRILENS_SELECT_ON_FOLDED", "1")
    assert _select_on_folded() is True
    monkeypatch.setenv("TRILENS_SELECT_ON_FOLDED", "0")
    assert _select_on_folded() is False


def test_the_absent_cells_are_really_there(pair):
    _, reencoded, _, absent = pair
    assert absent.any(), "the fixture must contain absent cells or it tests nothing"
    assert reencoded.min() == -1


def test_chi2_refuses_the_reencoded_matrix_unfolded(pair):
    _, reencoded, y, _ = pair
    with pytest.raises(ValueError, match="non-negative"):
        _chi2_chunked(reencoded, y)


def test_folded_chi2_reproduces_the_study_values(pair):
    folded, reencoded, y, _ = pair
    np.testing.assert_allclose(
        _chi2_chunked(reencoded, y, fold=True),
        _chi2_chunked(folded, y),
        rtol=0,
        atol=0,
    )


def test_folded_variance_reproduces_the_study_values(pair):
    folded, reencoded, _, _ = pair
    np.testing.assert_allclose(
        _variance_chunked(reencoded, fold=True),
        _variance_chunked(folded),
        rtol=0,
        atol=0,
    )


def test_unfolded_variance_really_does_differ(pair):
    """Without folding the filter reads a different column, which is why it is folded."""
    folded, reencoded, _, _ = pair
    assert not np.allclose(_variance_chunked(reencoded), _variance_chunked(folded))


def test_folding_does_not_touch_the_caller_s_array(pair):
    _, reencoded, y, _ = pair
    before = reencoded.copy()
    _chi2_chunked(reencoded, y, fold=True)
    _variance_chunked(reencoded, fold=True)
    np.testing.assert_array_equal(reencoded, before)


def test_chunking_does_not_change_the_answer(pair):
    folded, reencoded, y, _ = pair
    np.testing.assert_allclose(
        _chi2_chunked(reencoded, y, chunk=3, fold=True),
        _chi2_chunked(folded, y, chunk=10_000),
        rtol=0,
        atol=0,
    )
