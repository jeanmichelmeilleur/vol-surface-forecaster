"""GARCH-family variance forecasts and descriptive volatility diagnostics.

Models (decisions 18-21)
------------------------
Each ETF is fitted separately on daily close-to-close log returns r_t = mu + e_t:

    GARCH(1,1)    s2_t = w + a e2_{t-1} + b s2_{t-1}
    GJR(1,1,1)    s2_t = w + (a + g 1[e_{t-1} < 0]) e2_{t-1} + b s2_{t-1}
    EGARCH(1,1,1) ln s2_t = w + a (|z_{t-1}| - E|z|) + g z_{t-1} + b ln s2_{t-1}

by Gaussian quasi-maximum likelihood: only variance forecasts are scored, and the QML
estimates of the variance equation stay consistent when returns have fat tails
(Bollerslev and Wooldridge, 1992).

Timing matches the rest of the walk-forward: parameters are estimated on returns of
the training window only, then held fixed while the variance recursion is filtered
forward through each test date with returns known at that date. The forecast for
origin t is the mean of the 1- to h-step-ahead variance forecasts, the same units as
the target (the mean of RV over t+1, ..., t+h). Close-to-close variance and the RV
proxy (overnight plus Garman-Klass) estimate the same daily variance.

EGARCH has no closed-form multi-step forecast, so for h > 1 it is simulated with a
fixed seed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from arch import arch_model
from numpy.typing import NDArray
from scipy.optimize import minimize

from src.vol_forecast import Fitter, FloatArray, Predictor

SCALE = 100.0  # returns in percent: arch's optimizer is tuned for that scale
GARCH_SPECS = {
    "GARCH(1,1)": {"vol": "GARCH", "p": 1, "o": 0, "q": 1},
    "GJR-GARCH": {"vol": "GARCH", "p": 1, "o": 1, "q": 1},
    "EGARCH": {"vol": "EGARCH", "p": 1, "o": 1, "q": 1},
}
SIMULATIONS = 1000


# --------------------------------------------------------- hand-written GARCH(1,1)


def backcast(resid: NDArray[np.float64]) -> float:
    """Starting variance: exponentially weighted mean of the first 75 squared residuals.

    This is the convention `arch` uses, so the two likelihoods are comparable.
    """
    tau = min(75, len(resid))
    weights = 0.94 ** np.arange(tau)
    return float(np.sum(resid[:tau] ** 2 * weights / weights.sum()))


def garch11_variance(
    params: Sequence[float], returns: NDArray[np.float64], start: float
) -> NDArray[np.float64]:
    """Conditional variance path s2_t = w + a e2_{t-1} + b s2_{t-1}, with
    e_{-1}^2 and s2_{-1} both set to `start`."""
    mu, omega, alpha, beta = params
    resid = returns - mu
    s2 = np.empty_like(returns)
    s2[0] = omega + (alpha + beta) * start
    for t in range(1, len(returns)):
        s2[t] = omega + alpha * resid[t - 1] ** 2 + beta * s2[t - 1]
    return s2


def garch11_loglik(params: Sequence[float], returns: NDArray[np.float64]) -> float:
    """Gaussian log-likelihood  -1/2 sum[ ln(2 pi) + ln s2_t + e_t^2 / s2_t ].

    The starting variance is backcast once from residuals around the sample mean, as
    in `arch`, so it does not move with the trial value of mu.
    """
    resid = returns - params[0]
    s2 = garch11_variance(params, returns, backcast(returns - returns.mean()))
    return float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(s2) + resid**2 / s2))


def fit_garch11(returns: ArrayLike1D) -> dict[str, float]:
    """Maximize `garch11_loglik` subject to w > 0, a, b >= 0 and a + b < 1.

    Returns are expected in percent, like `arch`. Returns mu, omega, alpha, beta and
    the maximized log-likelihood.
    """
    r = np.asarray(returns, dtype=float)
    var = r.var()
    start = np.array([r.mean(), 0.05 * var, 0.08, 0.90])
    result = minimize(
        lambda p: -garch11_loglik(p, r),
        start,
        method="SLSQP",
        bounds=[(-10 * abs(r).mean(), 10 * abs(r).mean()), (1e-8, 2 * var), (0, 1), (0, 1)],
        constraints=[{"type": "ineq", "fun": lambda p: 0.99999 - p[2] - p[3]}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    mu, omega, alpha, beta = result.x
    return {"mu": mu, "omega": omega, "alpha": alpha, "beta": beta, "loglik": -result.fun}


ArrayLike1D = NDArray[np.float64] | pd.Series


# ----------------------------------------------------------------- walk-forward


def close_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily close-to-close log returns in percent, one column per ticker."""
    return SCALE * np.log(prices["Close"]).diff().iloc[1:]


def common_draws(size: int | tuple[int, ...]) -> NDArray[np.float64]:
    """The same standard normal draws for every origin (common random numbers).

    Simulated forecasts are then deterministic and cannot depend on other dates.
    """
    return np.random.default_rng(0).standard_normal(size)


def garch_forecasts(
    returns: pd.Series,
    train_dates: pd.DatetimeIndex,
    origins: pd.DatetimeIndex,
    horizon: int,
    spec: dict,
) -> pd.Series:
    """Fit on returns dated in `train_dates`; forecast from each date in `origins`.

    Returns the mean of the 1- to h-step variance forecasts, in daily (not percent)
    units, indexed by origin.
    """
    data = returns.loc[train_dates[0] : origins.max()].dropna()
    model = arch_model(data, mean="Constant", dist="normal", **spec)
    # arch estimates on data[:last_obs] (exclusive): the training dates only
    last_obs = int(data.index.searchsorted(train_dates[-1], side="right"))
    fitted = model.fit(last_obs=last_obs, disp="off")
    method = "simulation" if spec["vol"] == "EGARCH" and horizon > 1 else "analytic"
    forecast = fitted.forecast(
        horizon=horizon,
        start=origins.min(),
        method=method,
        simulations=SIMULATIONS,
        rng=common_draws,
    )
    mean_variance = forecast.variance.loc[origins].mean(axis=1)
    return mean_variance / SCALE**2


def make_garch_fitter(returns: pd.DataFrame, spec: dict) -> Fitter:
    """Wrap a GARCH specification in the walk-forward's fitter interface.

    `returns` holds the whole history; the fitter only estimates on the training
    window's dates, and each forecast at origin t filters returns up to t only.
    """

    def fitter(train: pd.DataFrame, horizon: int) -> Predictor:
        train_dates = train.index.get_level_values("date").unique().sort_values()

        def predict(rows: pd.DataFrame) -> FloatArray:
            out = pd.Series(index=rows.index, dtype=float)
            for ticker, group in rows.groupby(level="ticker"):
                origins = group.index.get_level_values("date")
                values = garch_forecasts(
                    returns[ticker], train_dates, pd.DatetimeIndex(origins), horizon, spec
                )
                out.loc[group.index] = values.reindex(origins).to_numpy()
            return out.to_numpy()

        return predict

    return fitter


def garch_fitters(prices: pd.DataFrame) -> dict[str, Fitter]:
    returns = close_returns(prices)
    return {name: make_garch_fitter(returns, spec) for name, spec in GARCH_SPECS.items()}


# ------------------------------------------------------------------ diagnostics


def sign_bias_test(z: ArrayLike1D) -> dict[str, float]:
    """Engle and Ng (1993) joint sign and size bias test on standardized residuals.

    Regress z_t^2 on S-_{t-1}, S-_{t-1} z_{t-1} and S+_{t-1} z_{t-1}, where S- flags a
    negative shock. Under a correctly specified symmetric model the three slopes are
    zero; n R^2 is chi-squared with 3 degrees of freedom.
    """
    from scipy.stats import chi2

    z = np.asarray(z, dtype=float)
    y, lag = z[1:] ** 2, z[:-1]
    neg = (lag < 0).astype(float)
    x = np.column_stack([np.ones_like(lag), neg, neg * lag, (1 - neg) * lag])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ beta
    r2 = 1 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    stat = len(y) * r2
    return {"sign_bias_stat": stat, "sign_bias_p": float(chi2.sf(stat, 3)),
            "negative_size_slope": float(beta[2])}


def volatility_diagnostics(
    returns: pd.DataFrame, acf_lags: Sequence[int] = (1, 5, 22, 66, 126, 250)
) -> pd.DataFrame:
    """Descriptive only (decision 18): no model is chosen from these numbers.

    Per ticker: ARCH-LM (5 lags) and Ljung-Box (10 lags) on squared returns; the Engle-
    Ng test on GARCH(1,1) standardized residuals (asymmetry a symmetric model misses);
    and the autocorrelation of |r_t| at long lags (slow decay suggests long memory).
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

    rows = {}
    for ticker in returns.columns:
        r = returns[ticker].dropna()
        e = r - r.mean()
        row = {
            "arch_lm_p": het_arch(e, nlags=5)[1],
            "ljung_box_sq_p": float(acorr_ljungbox(e**2, lags=[10])["lb_pvalue"].iloc[0]),
        }
        fit = arch_model(r, mean="Constant", dist="normal", **GARCH_SPECS["GARCH(1,1)"])
        result = fit.fit(disp="off")
        row.update(sign_bias_test(result.std_resid.dropna()))
        row["persistence_a_plus_b"] = result.params["alpha[1]"] + result.params["beta[1]"]
        absolute = r.abs()
        for lag in acf_lags:
            row[f"acf_abs_{lag}"] = absolute.autocorr(lag)
        rows[ticker] = row
    return pd.DataFrame(rows).T
