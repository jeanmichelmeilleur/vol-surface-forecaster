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

EGARCH has no closed-form multi-step forecast, so for h > 1 it is simulated with
the same fixed draws at every origin. Its forecasts use our own recursion, because
arch 9.0.0 forecasts EGARCH wrongly when alpha < 0. If an optimizer fails, decision
23 applies: restart from fixed starting values, else reuse the previous parameters.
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
# Decision 23a: arch's default of 100 stopped sensible fits early, and its flag then
# trusted an absurd one; fits that converge sooner are unaffected.
MAX_ITERATIONS = 5000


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


def starting_values(r: pd.Series, spec: dict) -> list[NDArray[np.float64]]:
    """Fixed restart points for decision 23, used only if the default fit fails.

    Ordered as arch's parameters: mu, omega, then alpha, gamma (if any), beta.
    """
    mean, var = float(r.mean()), float(r.var())
    if spec["vol"] == "EGARCH":
        grid = [(0.10, -0.10, 0.95), (0.15, -0.05, 0.90), (0.05, -0.15, 0.98)]
        return [np.array([mean, np.log(var) * (1 - b), a, g, b]) for a, g, b in grid]
    if spec["o"]:
        grid = [(0.03, 0.08, 0.90), (0.05, 0.15, 0.80), (0.01, 0.05, 0.93)]
        return [np.array([mean, var * (1 - a - g / 2 - b), a, g, b]) for a, g, b in grid]
    grid = [(0.05, 0.90), (0.10, 0.85), (0.03, 0.95)]
    return [np.array([mean, var * (1 - a - b), a, b]) for a, b in grid]


def estimate(
    r: pd.Series, spec: dict, previous: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], str]:
    """Quasi-maximum likelihood estimates on one training window (decision 23).

    Returns the parameters and how they were obtained: "default" (converged first
    time), "restart" (best converged fit from `starting_values`), "previous" (no fit
    converged: the asset's previous refit is reused) or "failed" (nothing to reuse).
    Only the window's own likelihood is used, never test-period losses.
    """
    model = arch_model(r, mean="Constant", dist="normal", **spec)
    options = {"maxiter": MAX_ITERATIONS}
    first = model.fit(disp="off", show_warning=False, options=options)
    if first.convergence_flag == 0:
        return first.params.to_numpy(), "default"
    best = None
    for start in starting_values(r, spec):
        fit = model.fit(
            starting_values=start, disp="off", show_warning=False, options=options
        )
        if fit.convergence_flag == 0 and (best is None or fit.loglikelihood > best.loglikelihood):
            best = fit
    if best is not None:
        return best.params.to_numpy(), "restart"
    if previous is not None:
        return previous, "previous"
    return first.params.to_numpy(), "failed"


SQRT_2_OVER_PI = float(np.sqrt(2 / np.pi))  # E|z| for a standard normal
LNSIGMA_MAX = float(np.log(np.finfo(np.float64).max)) - 0.1  # as in arch


def variance_bounds(resid: NDArray[np.float64], n_train: int) -> NDArray[np.float64]:
    """arch's loose variance bounds for t = 0, ..., n, computed without lookahead.

    Lower bound: EWMA(0.94) variance / 1e6, at least var / 1e8; upper bound: EWMA x
    1e6, between 1 + max e^2 and 1e7 (1 + max e^2). The EWMA at t uses residuals up
    to t - 1. arch takes var and max e^2 over all the data it is given; here they come
    from the first `n_train` residuals (the training window), so on the training
    window the bounds equal arch's, and later bounds use no future data.
    """
    tau = min(75, n_train)
    weights = 0.94 ** np.arange(tau)
    ewma = np.empty(len(resid) + 1)
    ewma[0] = (weights / weights.sum()) @ resid[:tau] ** 2
    for t in range(1, len(resid) + 1):
        ewma[t] = 0.06 * resid[t - 1] ** 2 + 0.94 * ewma[t - 1]
    train = resid[:n_train]
    largest = 1 + float(np.max(train**2))
    lower = np.maximum(ewma / 1e6, float(np.var(train)) / 1e8)
    upper = np.clip(ewma * 1e6, largest, 1e7 * largest)
    return np.column_stack([lower, upper])


def egarch_log_variance(
    params: Sequence[float], r: NDArray[np.float64], start: float, n_train: int | None = None
) -> NDArray[np.float64]:
    """ln s2_t for t = 0, ..., n (one step past the data), arch's EGARCH(1,1,1):

        ln s2_t = w + a (|z_{t-1}| - E|z|) + g z_{t-1} + b ln s2_{t-1},  z = e / s

    with ln s2_{-1} = `start` and no shock term at t = 0. Element n is the one-step
    forecast made at the last date. Written out because arch 9.0.0 forecasts EGARCH
    wrongly when alpha < 0 (see docs/decisions.md).

    As in arch, s2_t is kept inside `variance_bounds`. This matters when alpha < 0:
    a large positive shock then lowers variance, which enlarges the next standardized
    shock, and without the bounds variance can spiral to zero.
    """
    mu, omega, alpha, gamma, beta = params
    resid = r - mu
    n_train = len(r) if n_train is None else n_train
    # like arch, bounds come from residuals around the (training) sample mean
    bounds = variance_bounds(r - r[:n_train].mean(), n_train)
    ln_s2 = np.empty(len(r) + 1)
    for t in range(len(r) + 1):
        value = omega + beta * (start if t == 0 else ln_s2[t - 1])
        if t > 0:
            z = resid[t - 1] / np.exp(0.5 * ln_s2[t - 1])
            value += alpha * (abs(z) - SQRT_2_OVER_PI) + gamma * z
        s2 = np.exp(min(value, LNSIGMA_MAX))
        low, high = bounds[t]
        if s2 < low:
            s2 = low
        elif s2 > high:
            s2 = high + np.log(s2) - np.log(high)
        ln_s2[t] = np.log(s2)
    return ln_s2


def egarch_mean_forecast(
    params: Sequence[float], ln_s2_next: NDArray[np.float64], horizon: int
) -> NDArray[np.float64]:
    """Mean of the 1- to h-step variance forecasts, given each origin's one-step
    log variance. Steps 2..h are simulated with the same draws for every origin."""
    _, omega, alpha, gamma, beta = params
    if horizon == 1:
        return np.exp(ln_s2_next)
    z = common_draws((SIMULATIONS, horizon - 1))
    shock = alpha * (np.abs(z) - SQRT_2_OVER_PI) + gamma * z
    ln_s2 = np.repeat(ln_s2_next[:, None], SIMULATIONS, axis=1)  # origins x paths
    total = np.exp(ln_s2)
    for k in range(horizon - 1):
        ln_s2 = omega + shock[None, :, k] + beta * ln_s2
        total = total + np.exp(ln_s2)
    return (total / horizon).mean(axis=1)


def garch_forecasts(
    returns: pd.Series,
    train_dates: pd.DatetimeIndex,
    origins: pd.DatetimeIndex,
    horizon: int,
    spec: dict,
    params: NDArray[np.float64] | None = None,
) -> pd.Series:
    """Forecast from each date in `origins` with parameters estimated on the returns
    dated in `train_dates` (or the given `params`).

    The variance recursion is started from the backcast of the training window and
    filtered forward with returns up to each origin only. Returns the mean of the 1-
    to h-step variance forecasts, in daily (not percent) units, indexed by origin.
    """
    data = returns.loc[train_dates[0] : origins.max()].dropna()
    last_obs = int(data.index.searchsorted(train_dates[-1], side="right"))
    if params is None:
        params, _ = estimate(data.iloc[:last_obs], spec)
    train = data.iloc[:last_obs].to_numpy()
    start = backcast(train - train.mean())
    if spec["vol"] == "EGARCH":
        ln_s2 = egarch_log_variance(params, data.to_numpy(), float(np.log(start)), last_obs)
        next_step = pd.Series(ln_s2[1:], index=data.index)  # made at each date
        values = egarch_mean_forecast(params, next_step.loc[origins].to_numpy(), horizon)
        mean_variance = pd.Series(values, index=origins)
    else:
        model = arch_model(data, mean="Constant", dist="normal", **spec)
        fixed = model.fix(params, last_obs=last_obs)
        forecast = fixed.forecast(horizon=horizon, start=origins.min())
        mean_variance = forecast.variance.loc[origins].mean(axis=1)
    return mean_variance / SCALE**2


def make_garch_fitter(returns: pd.DataFrame, spec: dict) -> Fitter:
    """Wrap a GARCH specification in the walk-forward's fitter interface.

    Parameters are estimated per asset on the training window's dates when the
    fitter is called; each forecast at origin t filters returns up to t only. The
    fitter keeps each asset's last parameters (the decision 23 fallback) and logs
    how every refit was obtained in `fitter.log`.
    """
    previous: dict[str, NDArray[np.float64]] = {}
    log: list[tuple[pd.Timestamp, str, str]] = []

    def fitter(train: pd.DataFrame, horizon: int) -> Predictor:
        train_dates = train.index.get_level_values("date").unique().sort_values()
        params = {}
        for ticker in train.index.get_level_values("ticker").unique():
            r = returns[ticker].loc[train_dates[0] : train_dates[-1]].dropna()
            params[ticker], status = estimate(r, spec, previous.get(ticker))
            previous[ticker] = params[ticker]
            log.append((train_dates[-1], ticker, status))

        def predict(rows: pd.DataFrame) -> FloatArray:
            out = pd.Series(index=rows.index, dtype=float)
            for ticker, group in rows.groupby(level="ticker"):
                origins = pd.DatetimeIndex(group.index.get_level_values("date"))
                values = garch_forecasts(
                    returns[ticker], train_dates, origins, horizon, spec, params[ticker]
                )
                out.loc[group.index] = values.reindex(origins).to_numpy()
            return out.to_numpy()

        return predict

    fitter.log = log  # type: ignore[attr-defined]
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
