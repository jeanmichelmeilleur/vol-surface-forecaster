"""GARCH: the hand-written likelihood agrees with arch, and forecasts never look ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from arch import arch_model

import src.garch as g


def simulate_garch(n: int, params=(0.05, 0.05, 0.08, 0.90), seed: int = 1) -> np.ndarray:
    mu, omega, alpha, beta = params
    rng = np.random.default_rng(seed)
    r, s2, e_prev = np.empty(n), omega / (1 - alpha - beta), 0.0
    for t in range(n):
        s2 = omega + alpha * e_prev**2 + beta * s2
        e_prev = np.sqrt(s2) * rng.standard_normal()
        r[t] = mu + e_prev
    return r


@pytest.fixture(scope="module")
def returns() -> pd.Series:
    r = simulate_garch(2000)
    return pd.Series(r, index=pd.bdate_range("2015-01-01", periods=len(r)))


def test_hand_written_likelihood_equals_arch_at_the_same_parameters(returns) -> None:
    fitted = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
    params = fitted.params.to_numpy()
    assert g.garch11_loglik(params, returns.to_numpy()) == pytest.approx(fitted.loglikelihood, rel=1e-9)
    np.testing.assert_allclose(
        g.garch11_variance(params, returns.to_numpy(), g.backcast(returns.to_numpy() - returns.mean())),
        fitted.conditional_volatility.to_numpy() ** 2, rtol=1e-9,
    )


def test_hand_written_estimates_agree_with_arch(returns) -> None:
    fitted = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
    mine = g.fit_garch11(returns)
    np.testing.assert_allclose(
        [mine["mu"], mine["omega"], mine["alpha"], mine["beta"]],
        fitted.params.to_numpy(), atol=2e-3,
    )
    assert mine["loglik"] >= fitted.loglikelihood - 1e-4
    assert mine["alpha"] + mine["beta"] < 1


def test_estimates_recover_the_true_parameters() -> None:
    r = simulate_garch(20000, seed=3)
    mine = g.fit_garch11(r)
    np.testing.assert_allclose([mine["alpha"], mine["beta"]], [0.08, 0.90], atol=0.02)


@pytest.mark.parametrize("name", list(g.GARCH_SPECS))
@pytest.mark.parametrize("horizon", [1, 5])
def test_forecasts_ignore_returns_after_the_origin(returns, name, horizon) -> None:
    train = returns.index[:1000]
    origins = returns.index[1010:1031]
    base = g.garch_forecasts(returns, train, origins, horizon, g.GARCH_SPECS[name])
    shocked = returns.copy()
    shocked.iloc[1021:] *= 5  # from the 12th origin on; its own close is known at t
    again = g.garch_forecasts(shocked, train, origins, horizon, g.GARCH_SPECS[name])
    np.testing.assert_allclose(base.iloc[:11], again.iloc[:11], rtol=1e-10)
    assert not np.allclose(base.iloc[11:], again.iloc[11:])
    assert (base > 0).all()


def test_estimation_uses_the_training_window_only(returns) -> None:
    """Shocking returns after the window changes filtered variances but not the
    parameters, so a forecast from the last training day is unchanged."""
    train = returns.index[:1000]
    origin = pd.DatetimeIndex([returns.index[999]])
    spec = g.GARCH_SPECS["GJR-GARCH"]
    shocked = returns.copy()
    shocked.iloc[1000:] *= 5
    a = g.garch_forecasts(returns.iloc[:1100], train, origin, 1, spec)
    b = g.garch_forecasts(shocked.iloc[:1100], train, origin, 1, spec)
    np.testing.assert_allclose(a, b, rtol=1e-10)


def test_multi_step_forecast_is_mean_of_the_garch_term_structure(returns) -> None:
    train, origin = returns.index[:1000], pd.DatetimeIndex([returns.index[999]])
    spec = g.GARCH_SPECS["GARCH(1,1)"]
    fitted = arch_model(returns.iloc[:1000], mean="Constant", **spec).fit(disp="off")
    p = fitted.params
    persistence = p["alpha[1]"] + p["beta[1]"]
    long_run = p["omega"] / (1 - persistence)
    one = fitted.forecast(horizon=1).variance.iloc[-1, 0]
    path = [long_run + persistence**k * (one - long_run) for k in range(5)]
    got = g.garch_forecasts(returns, train, origin, 5, spec).iloc[0]
    assert got == pytest.approx(np.mean(path) / g.SCALE**2, rel=1e-8)


def test_sign_bias_detects_asymmetry() -> None:
    rng = np.random.default_rng(0)
    symmetric = rng.standard_normal(5000)
    assert g.sign_bias_test(symmetric)["sign_bias_p"] > 0.01
    z, out = rng.standard_normal(5000), np.empty(5000)
    out[0] = z[0]
    for t in range(1, 5000):
        out[t] = z[t] * np.sqrt(0.5 + 1.5 * (out[t - 1] < 0) * out[t - 1] ** 2)
    assert g.sign_bias_test(out)["sign_bias_p"] < 1e-6
