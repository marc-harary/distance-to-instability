"""Regression tests for prior-aware DTI experiments."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "experiments" / "bayesian_dti.py"
sys.path.insert(0, str(ROOT / "experiments"))
SPEC = importlib.util.spec_from_file_location("bayesian_dti", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_posterior_shift_identity() -> None:
    prior = 0.17
    bot0, bot1 = 0.4, 0.2
    extra0, extra1 = 0.1, 0.05
    exact = MODULE.posterior(prior, bot1, bot0)
    fast = MODULE.posterior(prior, bot1 + extra1, bot0 + extra0)
    denominator = (
        (prior * (bot1 + extra1) + (1 - prior) * (bot0 + extra0))
        * (prior * bot1 + (1 - prior) * bot0)
    )
    expected = prior * (1 - prior) * (extra1 * bot0 - bot1 * extra0) / denominator
    assert abs((fast - exact) - expected) < 1e-14


def test_complete_quick_study() -> None:
    summary, rows = MODULE.run_study(True)
    assert summary["families"] == 3
    assert summary["complete_histogram_states"] == 637
    assert summary["rows"] == 15
    assert summary["maximum_regret_bound_violation"] <= 1e-12
    assert all(
        row["fast_oracle_completion_regret"]
        <= row["release_deficit_regret_bound"] + 1e-12
        for row in rows
    )
    assert all(
        row["quotient_private_channel"]["maximum_equality_residual"] <= 1e-10
        for row in rows
    )
