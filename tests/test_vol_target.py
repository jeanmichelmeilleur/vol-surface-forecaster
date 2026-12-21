"""Volatility targeting: weights, costs and the statistical tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.vol_target as vt


def test_weights_hit_target_and_respect_the_cap() -> None:
    daily_var = pd.Series([0.30**2, 0.15**2, 0.05**2]) / 252
    np.testing.assert_allclose(vt.target_weights(daily_var), [0.5, 1.0, 1.5])


def test_weekly_returns_compound_between_rebalancing_dates() -> None:
    idx = pd.bdate_range("2020-01-01", periods=11)
    close = pd.Series(np.linspace(100, 110, 11), index=idx)
    out = vt.weekly_returns(close, pd.Series(0.05, index=idx), idx[::5])
    assert out["spy"].iloc[0] == pytest.approx(105 / 100 - 1)
    assert out["rf"].iloc[0] == pytest.approx(np.exp(0.05 * 5 / 252) - 1)
    assert len(out) == 2


def test_costs_scale_with_weight_changes() -> None:
    idx = pd.bdate_range("2020-01-01", periods=3)
    weekly = pd.DataFrame({"spy": [0.01, 0.01, 0.01], "rf": [0.0, 0.0, 0.0]}, index=idx)
    out = vt.strategy_excess(pd.Series([1.0, 1.5, 1.5], index=idx), weekly)
    np.testing.assert_allclose(out["turnover"], [1.0, 0.5, 0.0])
    np.testing.assert_allclose(out["excess"], [0.01 - 0.0002, 0.015 - 0.0001, 0.015])


def test_regression_recovers_alpha_and_beta() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000) * 0.02
    y = 0.001 + 0.8 * x + rng.standard_normal(20000) * 0.005
    out = vt.newey_west_regression(y, x)
    assert out["beta"] == pytest.approx(0.8, abs=0.01)
    assert out["alpha"] == pytest.approx(0.001, abs=1e-4) and out["alpha_t"] > 10


def test_sharpe_test_is_quiet_for_identical_and_loud_for_different_strategies() -> None:
    rng = np.random.default_rng(1)
    a = 0.001 + 0.02 * rng.standard_normal(5000)
    same = vt.sharpe_difference_test(a, 2 * a)  # leverage does not change the Sharpe ratio
    assert same["diff"] == pytest.approx(0.0, abs=1e-12)
    b = 0.004 + 0.02 * rng.standard_normal(5000)
    assert vt.sharpe_difference_test(b, a)["p"] < 0.001


def test_max_drawdown() -> None:
    excess = pd.Series([0.1, -0.5, 0.2])
    assert vt.max_drawdown(excess, pd.Series([0.0, 0.0, 0.0])) == pytest.approx(-0.5)
