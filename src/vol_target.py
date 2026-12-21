"""Volatility targeting (Moreira and Muir, 2017) driven by walk-forward forecasts.

Rules (decisions 31-35, frozen before running)
----------------------------------------------
At every fifth close t the strategy sets its weight in SPY to

    w_t = min(0.15 / sqrt(252 f_t), 1.5),   f_t = 5-day variance forecast made at t

and holds it for the next five trading days; the rest of the capital earns the 13-week
T-bill rate (a weight above 1 borrows at that rate). A weight change costs 2 bp per
unit. Weekly excess return over the T-bill:

    x_t = w_t (R_SPY - R_f) - 0.0002 |w_t - w_{t-1}|

Success: alpha of x on SPY's excess return, Newey-West t above 2 (4 lags).
Secondary: Sharpe difference with the Ledoit-Wolf (2008) HAC test, maximum drawdown
and turnover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]
TARGET_VOL = 0.15
MAX_WEIGHT = 1.5
STEP = 5
COST = 0.0002
WEEKS_PER_YEAR = 252 / STEP
NW_LAGS = 4


def weekly_returns(close: pd.Series, rate: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """SPY and T-bill returns from each rebalancing date to the next one."""
    close = close.reindex(dates)
    spy = close.shift(-1) / close - 1
    rf = np.exp(rate.reindex(dates) * STEP / 252) - 1  # rate known at the rebalance
    return pd.DataFrame({"spy": spy, "rf": rf}).iloc[:-1]


def target_weights(variance_forecast: pd.Series) -> pd.Series:
    """min(target / forecast vol, cap); forecasts are daily variances."""
    vol = np.sqrt(252 * variance_forecast)
    return (TARGET_VOL / vol).clip(lower=0.0, upper=MAX_WEIGHT)


def strategy_excess(weights: pd.Series, weekly: pd.DataFrame) -> pd.DataFrame:
    """Weekly excess return after costs, and turnover, for a weight series."""
    w = weights.reindex(weekly.index)
    turnover = w.diff().abs().fillna(w.abs())  # first week buys the initial position
    excess = w * (weekly["spy"] - weekly["rf"]) - COST * turnover
    return pd.DataFrame({"weight": w, "excess": excess, "turnover": turnover})


def newey_west_regression(y: FloatArray, x: FloatArray, lags: int = NW_LAGS) -> dict[str, float]:
    """OLS of y on [1, x] with Newey-West standard errors."""
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    scores = X * u[:, None]
    S = scores.T @ scores
    for lag in range(1, lags + 1):
        g = scores[lag:].T @ scores[:-lag]
        S += (1 - lag / (lags + 1)) * (g + g.T)
    bread = np.linalg.inv(X.T @ X)
    cov = bread @ S @ bread
    return {"alpha": beta[0], "beta": beta[1], "alpha_t": beta[0] / np.sqrt(cov[0, 0])}


def sharpe_difference_test(a: FloatArray, b: FloatArray, lags: int = NW_LAGS) -> dict[str, float]:
    """Ledoit and Wolf (2008) test of SR_a = SR_b by the delta method with a HAC
    (Newey-West) covariance of (a, b, a^2, b^2). Per-period Sharpe ratios."""
    v = np.column_stack([a, b, a**2, b**2])
    n = len(v)
    mu = v.mean(axis=0)
    e = v - mu
    psi = e.T @ e / n
    for lag in range(1, lags + 1):
        g = e[lag:].T @ e[:-lag] / n
        psi += (1 - lag / (lags + 1)) * (g + g.T)
    m1, m2, s1, s2 = mu
    var1, var2 = s1 - m1**2, s2 - m2**2
    diff = m1 / np.sqrt(var1) - m2 / np.sqrt(var2)
    grad = np.array([
        s1 / var1**1.5, -s2 / var2**1.5, -0.5 * m1 / var1**1.5, 0.5 * m2 / var2**1.5,
    ])
    se = float(np.sqrt(grad @ psi @ grad / n))
    return {"diff": float(diff), "se": se, "p": float(2 * norm.sf(abs(diff / se)))}


def max_drawdown(excess: pd.Series, rf: pd.Series) -> float:
    """Largest peak-to-trough fall of the total-return wealth path."""
    wealth = (1 + excess + rf).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def evaluate(excess: pd.DataFrame, benchmark: pd.Series, rf: pd.Series) -> dict[str, float]:
    """Annualized summary of one strategy against buy-and-hold excess returns."""
    x = excess["excess"].to_numpy()
    reg = newey_west_regression(x, benchmark.to_numpy())
    sharpe = sharpe_difference_test(x, benchmark.to_numpy())
    return {
        "mean %": 100 * WEEKS_PER_YEAR * x.mean(),
        "vol %": 100 * np.sqrt(WEEKS_PER_YEAR) * x.std(ddof=1),
        "Sharpe": np.sqrt(WEEKS_PER_YEAR) * x.mean() / x.std(ddof=1),
        "alpha %": 100 * WEEKS_PER_YEAR * reg["alpha"],
        "alpha t": reg["alpha_t"],
        "beta": reg["beta"],
        "Sharpe diff p": sharpe["p"],
        "max DD %": 100 * max_drawdown(excess["excess"], rf),
        "avg weight": float(excess["weight"].mean()),
        "turnover / yr": WEEKS_PER_YEAR * float(excess["turnover"].mean()),
    }
