"""Model-free implied variance from the SVI surface, and the variance risk premium.

Model-free implied variance
---------------------------
A variance swap on ln S pays the realized variance; under the risk-neutral measure its
fair strike is (Demeterfi, Derman, Kamal and Zou, 1999; continuous monitoring, no
jumps)

    K_var = -2 E[ln(S_T / F)] / T = (2 / T) int Q(K) / K^2 dK  (forward units)

where Q is the undiscounted out-of-the-money option price. With x = ln(S_T / F) and
the SVI density p(x) of Gatheral (2004), the first form is a one-dimensional integral.
The second, Carr-Madan form uses Black prices from the same SVI total variance w(k):

    K_var = (2 / T) int c(k) e^{-k} dk,  c(k) = undiscounted OTM price / F at k

The two agree for an arbitrage-free slice, which the tests check. The VIX applies the
second form to listed SPX strikes, truncated and discretized; using a fitted smile
avoids truncation but extrapolates SVI's linear wings.

30-day interpolation follows the VIX: linear in total variance between the two
expiries that bracket 30 calendar days, annualized over 30/365.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from src.svi import SVIParams, risk_neutral_density

FloatArray = NDArray[np.float64]
GRID = np.linspace(-6.0, 4.0, 200_001)  # log-moneyness; density is negligible outside


def _trapezoid(y: FloatArray, x: FloatArray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def density_moments(params: SVIParams, k: ArrayLike = GRID) -> dict[str, float]:
    """Mass, E[e^x] (must be 1: the forward is a martingale) and E[x] of the density."""
    k_ = np.asarray(k, dtype=float)
    p = np.where(np.isfinite(density := risk_neutral_density(params, k_)), density, 0.0)
    return {
        "mass": _trapezoid(p, k_),
        "mean_exp": _trapezoid(p * np.exp(k_), k_),
        "mean_log": _trapezoid(p * k_, k_),
    }


def variance_swap_from_density(params: SVIParams, T: float, k: ArrayLike = GRID) -> float:
    """Annualized fair variance -2 E[ln(S_T/F)] / T from the SVI density."""
    return -2.0 * density_moments(params, k)["mean_log"] / T


def otm_black_price(params: SVIParams, k: ArrayLike) -> FloatArray:
    """Undiscounted out-of-the-money Black price in forward units at log-moneyness k:
    puts for k < 0, calls for k >= 0, with total variance w(k) from SVI."""
    k_ = np.asarray(k, dtype=float)
    root = np.sqrt(params.total_variance(k_))
    d1 = -k_ / root + root / 2
    d2 = d1 - root
    call = norm.cdf(d1) - np.exp(k_) * norm.cdf(d2)
    put = np.exp(k_) * norm.cdf(-d2) - norm.cdf(-d1)
    return np.where(k_ >= 0, call, put)


def variance_swap_carr_madan(params: SVIParams, T: float, k: ArrayLike = GRID) -> float:
    """Annualized fair variance (2 / T) int c(k) e^{-k} dk from SVI option prices."""
    k_ = np.asarray(k, dtype=float)
    return 2.0 * _trapezoid(otm_black_price(params, k_) * np.exp(-k_), k_) / T


def interpolate_variance(
    variances: Mapping[float, float], target_years: float = 30 / 365
) -> tuple[float, float, float]:
    """VIX-style 30-day variance: linear in total variance between the expiries that
    bracket `target_years`, annualized. Returns (variance, T_near, T_next).

    `variances` maps expiry T (years) to annualized fair variance.
    """
    expiries = np.array(sorted(variances))
    below, above = expiries[expiries <= target_years], expiries[expiries >= target_years]
    if len(below) == 0 or len(above) == 0:
        raise ValueError(f"no expiries bracket {target_years:.4f} years")
    t1, t2 = float(below.max()), float(above.min())
    if t1 == t2:
        return float(variances[t1]), t1, t2
    weight = (t2 - target_years) / (t2 - t1)
    total = weight * t1 * variances[t1] + (1 - weight) * t2 * variances[t2]
    return total / target_years, t1, t2


def strike_density(params: SVIParams, forward: float, k: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Breeden-Litzenberger density of S_T on strikes: q(K) = p(k) / K, K = F e^k.

    Equal to e^{rT} d^2 C / dK^2; computed from the SVI density, which is that second
    derivative in closed form.
    """
    k_ = np.asarray(k, dtype=float)
    strikes = forward * np.exp(k_)
    return strikes, risk_neutral_density(params, k_) / strikes


# ------------------------------------------------------------ variance risk premium

TRADING_DAYS = 252


def forward_realized_variance(close: pd.Series, horizon: int = 21) -> pd.Series:
    """Annualized realized variance over the next `horizon` trading days (decision 25):

        RV_t = (252 / h) sum_{i=1..h} ln(S_{t+i} / S_{t+i-1})^2

    indexed by t, NaN where the window is not yet complete. This is how a variance
    swap settles (zero-mean convention).
    """
    squared = np.log(close).diff() ** 2
    total = squared.rolling(horizon).sum().shift(-horizon)
    return TRADING_DAYS / horizon * total


def newey_west_mean(x: pd.Series, lags: int) -> dict[str, float]:
    """Sample mean with a Newey-West (Bartlett) standard error, for overlapping data."""
    values = x.dropna().to_numpy(dtype=float)
    n, mean = len(values), float(values.mean())
    e = values - mean
    long_run = e @ e / n
    for lag in range(1, lags + 1):
        long_run += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    se = float(np.sqrt(long_run / n))
    return {"mean": mean, "se": se, "t": mean / se, "n": n}


def variance_risk_premium(
    vix: pd.Series, close: pd.Series, forecasts: pd.DataFrame | None = None, horizon: int = 21
) -> pd.DataFrame:
    """Ex-post and ex-ante VRP in annualized variance units (decisions 25-26).

    `vix` is in percent; `forecasts` holds daily-variance forecasts of the mean over
    the next `horizon` days (one column per model), indexed by date. Columns: implied
    (VIX^2), realized, vrp_ex_post, and expected_<model>, vrp_ex_ante_<model>.
    """
    implied = (vix / 100) ** 2
    out = pd.DataFrame({"implied": implied, "realized": forward_realized_variance(close, horizon)})
    out = out.dropna(subset=["implied"])
    out["vrp_ex_post"] = out["implied"] - out["realized"]
    if forecasts is not None:
        for model in forecasts.columns:
            expected = TRADING_DAYS * forecasts[model].reindex(out.index)
            out[f"expected_{model}"] = expected
            out[f"vrp_ex_ante_{model}"] = out["implied"] - expected
    return out
