import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from trilens.experiments.published_baselines import AB, load_rule, load_stack, nap


def test_nap_is_zero_for_a_constant_score():
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    assert abs(nap(y, np.ones(6))) < 1e-9


def test_nap_is_one_for_a_perfect_ranking():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert abs(nap(y, np.array([0.1, 0.2, 0.9, 0.95])) - 1.0) < 1e-9


def test_nap_is_nan_when_a_class_is_almost_absent():
    y = np.array([0.0, 0.0, 0.0, 1.0])
    assert np.isnan(nap(y, np.array([0.1, 0.2, 0.3, 0.4])))


def test_load_stack_keeps_indices_and_names(tmp_path):
    f = tmp_path / "predictions_saved.npz"
    np.savez(
        f,
        test_ens_probs=np.array([[0.1, 0.9], [0.8, 0.2]]),
        test_indices=np.array([7, 11]),
        antibiotic_names=np.array(["AMP", "CIP"]),
    )
    df = load_stack(f)
    assert list(df.index) == [7, 11]
    assert list(df.columns) == ["AMP", "CIP"]
    assert df.loc[11, "AMP"] == pytest.approx(0.8)


def test_load_rule_calls_a_strain_carrying_a_matching_gene(tmp_path):
    pd.DataFrame({"blaTEM-1": [1, 0], "acrF": [1, 1]}, index=[3, 4]).to_csv(tmp_path / "acquired.csv")
    pd.DataFrame({"gyrA_S83L": [0, 1]}, index=[3, 4]).to_csv(tmp_path / "point.csv")
    rule = load_rule(tmp_path)
    assert list(rule.columns) == AB
    assert rule.loc[3, "AMP"] == 1.0
    assert rule.loc[4, "AMP"] == 0.0
    assert rule.loc[4, "CIP"] == 1.0
    assert rule.loc[3, "CIP"] == 0.0


def test_the_step_refuses_clearly_when_the_stack_predictions_are_absent(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "trilens.experiments.published_baselines", "--stack", str(tmp_path / "nope.npz")],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    assert "is missing" in r.stderr
