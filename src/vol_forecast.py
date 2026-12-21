"""Realized volatility forecasting with strict walk-forward validation.

Realized variance proxy
-----------------------
Free intraday history is too short for a long study, so daily variance is estimated
from OHLC bars as squared overnight return plus Garman-Klass intraday variance:

    RV_t = ln(O_t / C_{t-1})^2 + 0.5 ln(H_t / L_t)^2 - (2 ln 2 - 1) ln(C_t / O_t)^2

This is noisier than 5-minute realized variance but far less noisy than r_t^2.

Timing
------
Features at date t use data up to the close of t. The target is the mean of RV over
t+1, ..., t+h. A training row s is usable at forecast date t only once its target is
fully observed, s + h <= t, so the last h - 1 rows before t are purged.

Losses
------
QLIKE(RV, f) = RV/f - ln(RV/f) - 1 on variances. It is robust to noise in the RV
proxy (Patton, 2011), and penalizes under-prediction more than over-prediction. RMSE
is in annualized volatility points, which is easier to read but is not noise-robust.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

TRADING_DAYS = 252
VARIANCE_FLOOR = 1e-7  # 0.5% annualized vol; keeps logs and QLIKE finite
HAR_FEATURES = ["log_rv_d", "log_rv_w", "log_rv_m"]
POOLED_FEATURES = [
    *HAR_FEATURES,
    "mkt_log_rv_d", "mkt_log_rv_w", "mkt_log_rv_m",
    "neg_return", "neg_return_w",
]
MODELS = ["EWMA", "HAR-RV", "Ridge (pooled)", "HGB (pooled)"]


# ------------------------------------------------------------------ data and features


def realized_variance(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily variance proxy per asset (see the module docstring), in daily units.

    `prices` has columns (field, ticker), with fields Open, High, Low and Close. The
    first date is dropped, because it has no previous close.
    """
    o, h, l, c = (np.log(prices[field]) for field in ("Open", "High", "Low", "Close"))
    overnight = (o - c.shift(1)) ** 2
    intraday = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    return (overnight + intraday).iloc[1:].clip(lower=VARIANCE_FLOOR)


def build_panel(prices: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Features and target, indexed by (date, ticker).

    Own features are the HAR components: log of mean RV over 1, 5 and 22 days. The
    mkt_ columns average those across assets on the same date, which carries the
    commonality effect of Zhang et al. `neg_return` and `neg_return_w` are the
    downside parts of the 1- and 5-day returns (leverage effect). `ewma` is the
    RiskMetrics forecast. `target` is NaN where the future is not yet observed.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    rv = realized_variance(prices)
    returns = np.log(prices["Close"]).diff().iloc[1:]
    features: dict[str, pd.DataFrame] = {
        "log_rv_d": np.log(rv),
        "log_rv_w": np.log(rv.rolling(5).mean()),
        "log_rv_m": np.log(rv.rolling(22).mean()),
    }
    for name in HAR_FEATURES:
        average = features[name].mean(axis=1)
        features[f"mkt_{name}"] = pd.DataFrame({c: average for c in rv.columns})
    features["neg_return"] = returns.clip(upper=0.0)
    features["neg_return_w"] = returns.rolling(5).sum().clip(upper=0.0)
    features["ewma"] = ewma_variance(rv)
    ready = features["log_rv_m"].notna().all(axis=1)  # before adding the target
    features["target"] = rv.rolling(horizon).mean().shift(-horizon)
    panel = pd.concat({k: v[ready] for k, v in features.items()}, axis=1)
    panel = panel.stack(level=1, future_stack=True)
    return panel.rename_axis(["date", "ticker"]).sort_index()


def ewma_variance(rv: pd.DataFrame, decay: float = 0.94) -> pd.DataFrame:
    """RiskMetrics recursion v_t = decay v_{t-1} + (1 - decay) RV_t.

    The value at t uses RV up to t and is the forecast for every later day.
    """
    return rv.ewm(alpha=1.0 - decay, adjust=False).mean()


# ----------------------------------------------------------------------------- models

# A fitter takes training rows and returns a function from rows to variance forecasts.
Predictor = Callable[[pd.DataFrame], FloatArray]
Fitter = Callable[[pd.DataFrame, int], Predictor]


def _with_smearing(model: Pipeline | LinearRegression, x: pd.DataFrame, y: FloatArray):
    """Fit on log variance, returning exp(prediction) times Duan's smearing factor.

    E[RV] = exp(log forecast) * E[exp(residual)], so exponentiating alone is biased low.
    """
    model.fit(x, np.log(y))
    factor = float(np.mean(np.exp(np.log(y) - model.predict(x))))
    return lambda rows: factor * np.exp(model.predict(rows))


def fit_har(train: pd.DataFrame, horizon: int) -> Predictor:
    """Log HAR-RV (Corsi, 2009), one OLS regression per asset."""
    fitted = {
        ticker: _with_smearing(
            LinearRegression(), rows[HAR_FEATURES], rows["target"].to_numpy()
        )
        for ticker, rows in train.groupby(level="ticker")
    }

    def predict(rows: pd.DataFrame) -> FloatArray:
        out = pd.Series(index=rows.index, dtype=float)
        for ticker, group in rows.groupby(level="ticker"):
            out.loc[group.index] = fitted[ticker](group[HAR_FEATURES])
        return out.to_numpy()

    return predict


def _design(rows: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Pooled features plus one indicator column per asset."""
    names = rows.index.get_level_values("ticker")
    dummies = {f"is_{t}": (names == t).astype(float) for t in tickers}
    return rows[POOLED_FEATURES].assign(**dummies)


def fit_ridge(
    train: pd.DataFrame,
    horizon: int,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
) -> Predictor:
    """Pooled Ridge on log variance.

    alpha is the QLIKE winner on the last fifth of the training window, after fitting
    on the part before it with the same h-day purge. The scaler sits inside the
    pipeline, so it only ever sees rows used for fitting.
    """
    tickers = sorted(train.index.get_level_values("ticker").unique())
    inner, holdout = _time_split(train, horizon)

    def fit(rows: pd.DataFrame, alpha: float) -> Predictor:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        predict = _with_smearing(
            model, _design(rows, tickers), rows["target"].to_numpy()
        )
        return lambda new: predict(_design(new, tickers))

    target = holdout["target"].to_numpy()
    scores = [qlike(target, fit(inner, a)(holdout)).mean() for a in alphas]
    return fit(train, alphas[int(np.argmin(scores))])


HGB_FIXED = {"learning_rate": 0.05, "max_leaf_nodes": 8, "min_samples_leaf": 100}
# Decision 17, frozen before running: the sensitivity grid for gradient boosting.
HGB_GRID = [
    {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": leaf}
    for lr in (0.05, 0.1)
    for leaves in (8, 31)
    for leaf in (100, 20)
]


def _time_split(train: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on the first four fifths of the window, validate on the last fifth.

    Targets of the fitting rows end h days later, so the last h rows before the split
    are purged, exactly as in the walk-forward itself.
    """
    dates = train.index.get_level_values("date")
    unique = dates.unique().sort_values()
    split = int(0.8 * len(unique))
    return train[dates <= unique[split - horizon]], train[dates > unique[split]]


def _fit_hgb_with(train: pd.DataFrame, settings: dict) -> Predictor:
    tickers = sorted(train.index.get_level_values("ticker").unique())
    model = HistGradientBoostingRegressor(
        loss="gamma",
        max_iter=150,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
        **settings,
    )
    scale = float(train["target"].mean())  # daily variances are ~1e-4
    model.fit(_design(train, tickers), train["target"] / scale)
    return lambda rows: scale * model.predict(_design(rows, tickers))


def fit_hgb(train: pd.DataFrame, horizon: int) -> Predictor:
    """Pooled gradient boosting with gamma loss, whose deviance is 2 x QLIKE.

    The log link keeps forecasts positive and models E[RV] directly, so no smearing is
    needed. Settings are fixed in advance and deliberately conservative. Early stopping
    is off because scikit-learn would pick its validation rows at random across time.
    """
    return _fit_hgb_with(train, HGB_FIXED)


def fit_hgb_tuned(
    train: pd.DataFrame, horizon: int, grid: Sequence[dict] = HGB_GRID
) -> Predictor:
    """Sensitivity check only (decision 17): gradient boosting with its settings chosen
    from `grid` by QLIKE on a time-ordered validation block, as Ridge chooses alpha.

    The chosen settings are stored on the returned function as `.settings`.
    """
    inner, holdout = _time_split(train, horizon)
    target = holdout["target"].to_numpy()
    scores = [qlike(target, _fit_hgb_with(inner, s)(holdout)).mean() for s in grid]
    best = dict(grid[int(np.argmin(scores))])
    predict = _fit_hgb_with(train, best)
    predict.settings = best  # type: ignore[attr-defined]
    return predict


FITTERS: dict[str, Fitter] = {
    "HAR-RV": fit_har,
    "Ridge (pooled)": fit_ridge,
    "HGB (pooled)": fit_hgb,
}


# ----------------------------------------------------------------------- walk-forward


@dataclass(frozen=True)
class Fold:
    """One refit: integer positions into the sorted dates, with inclusive ends."""

    train_start: int
    train_end: int
    test_start: int
    test_end: int


def walk_forward_folds(n_dates: int, horizon: int, window: int, step: int) -> list[Fold]:
    """Rolling folds where the last training target is known at the first test date.

    The training target at position s covers s+1, ..., s+horizon, so the window ends at
    test_start - horizon.
    """
    if min(n_dates, horizon, window, step) < 1:
        raise ValueError("all arguments must be positive")
    folds = []
    for start in range(window + horizon - 1, n_dates, step):
        end = start - horizon
        folds.append(
            Fold(end - window + 1, end, start, min(start + step, n_dates) - 1)
        )
    return folds


def limit_to_training_range(
    forecast: FloatArray, rows: pd.DataFrame, train: pd.DataFrame
) -> FloatArray:
    """Clip each forecast to the range of that asset's target in the training window.

    This is the "insanity filter" common in the HAR literature. Models of log variance
    extrapolate exponentially: without it, pooled Ridge forecast 640% volatility for
    IWM on 2020-03-12. The limits use training rows only. The cost is that a fitted
    model cannot forecast a new record.
    """
    limits = train["target"].groupby(level="ticker").agg(["min", "max"])
    limits = limits.reindex(rows.index.get_level_values("ticker"))
    return np.clip(forecast, limits["min"].to_numpy(), limits["max"].to_numpy())


def walk_forward_forecasts(
    panel: pd.DataFrame,
    horizon: int = 1,
    *,
    window: int = 1000,
    step: int = 21,
    fitters: dict[str, Fitter] | None = None,
    limit_range: bool = True,
) -> pd.DataFrame:
    """Out-of-sample variance forecasts for every model, on identical rows.

    Models are refitted every `step` trading days on the last `window` days and then
    forecast with features that update daily. `horizon` must match `build_panel`.
    `limit_range` applies `limit_to_training_range` to every fitted model.

    Returns
    -------
    Columns `realized` (NaN if not yet observed), then one per model, in daily variance
    units, indexed by (forecast origin date, ticker).
    """
    fitters = FITTERS if fitters is None else fitters
    dates = panel.index.get_level_values("date")
    unique = dates.unique().sort_values()
    position = unique.get_indexer(dates)
    folds = walk_forward_folds(len(unique), horizon, window, step)
    if not folds:
        raise ValueError(f"{len(unique)} dates are too few for a {window}-day window")
    blocks = []
    for fold in folds:
        train = panel[(position >= fold.train_start) & (position <= fold.train_end)]
        test = panel[(position >= fold.test_start) & (position <= fold.test_end)]
        block = pd.DataFrame({"realized": test["target"], "EWMA": test["ewma"]})
        for name, fit in fitters.items():
            forecast = fit(train, horizon)(test.drop(columns="target"))
            if limit_range:
                forecast = limit_to_training_range(forecast, test, train)
            block[name] = forecast
        blocks.append(block)
    logger.info("h=%d: %d refits from %s", horizon, len(folds), unique[folds[0].test_start])
    return pd.concat(blocks)


# ------------------------------------------------------------------------- evaluation


def qlike(realized: ArrayLike, forecast: ArrayLike) -> FloatArray:
    """RV/f - ln(RV/f) - 1 per observation: zero if exact, positive otherwise."""
    ratio = np.asarray(realized, dtype=float) / np.asarray(forecast, dtype=float)
    return ratio - np.log(ratio) - 1.0


def annualized_vol(variance: ArrayLike) -> FloatArray:
    """Annualized volatility in percentage points from daily variance."""
    return 100.0 * np.sqrt(TRADING_DAYS * np.asarray(variance, dtype=float))


def observation_losses(forecasts: pd.DataFrame, loss: str = "qlike") -> pd.DataFrame:
    """Loss per row and model. `loss` is 'qlike' or 'se_vol' (squared vol points)."""
    scored = forecasts.dropna(subset=["realized"])
    realized = scored["realized"].to_numpy()
    models = [c for c in scored.columns if c != "realized"]
    if loss == "qlike":
        columns = {m: qlike(realized, scored[m]) for m in models}
    elif loss == "se_vol":
        actual = annualized_vol(realized)
        columns = {m: (actual - annualized_vol(scored[m])) ** 2 for m in models}
    else:
        raise ValueError("loss must be 'qlike' or 'se_vol'")
    return pd.DataFrame(columns, index=scored.index)


def loss_table(forecasts: pd.DataFrame, by_ticker: bool = False) -> pd.DataFrame:
    """Mean QLIKE and RMSE (vol points) per model, pooled or split by asset."""
    parts = {
        "QLIKE": observation_losses(forecasts, "qlike"),
        "RMSE (vol pts)": observation_losses(forecasts, "se_vol"),
    }
    if by_ticker:
        means = {k: v.groupby(level="ticker").mean().T for k, v in parts.items()}
        means["RMSE (vol pts)"] = np.sqrt(means["RMSE (vol pts)"])
        return pd.concat(means, axis=1)
    table = pd.DataFrame({k: v.mean() for k, v in parts.items()})
    table["RMSE (vol pts)"] = np.sqrt(table["RMSE (vol pts)"])
    table["QLIKE vs EWMA"] = table["QLIKE"] / table.loc["EWMA", "QLIKE"] - 1.0
    return table


@dataclass(frozen=True)
class DMResult:
    """Diebold-Mariano test. A negative mean difference favours the first model."""

    mean_difference: float
    statistic: float
    p_value: float
    n: int
    lags: int


def diebold_mariano(
    loss_a: ArrayLike, loss_b: ArrayLike, horizon: int = 1
) -> DMResult:
    """Two-sided test of equal expected loss for two time-ordered loss series.

    The variance of the mean difference is Newey-West with
    max(h - 1, floor(4 (n/100)^(2/9))) lags: overlapping h-day targets correlate up to
    lag h - 1, and volatility clustering adds more. The Harvey-Leybourne-Newbold factor
    and Student t critical values correct for sample size.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = d.size
    if n < 10 or not np.isfinite(d).all():
        raise ValueError("need at least 10 finite loss differences")
    lags = min(max(horizon - 1, int(4 * (n / 100) ** (2 / 9))), n - 1)
    centred = d - d.mean()
    variance = float(centred @ centred) / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        variance += 2 * weight * float(centred[lag:] @ centred[:-lag]) / n
    if variance <= 0:
        return DMResult(float(d.mean()), 0.0, 1.0, n, lags)  # identical forecasts
    correction = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = float(correction * d.mean() / np.sqrt(variance / n))
    p_value = float(2 * student_t.sf(abs(statistic), df=n - 1))
    return DMResult(float(d.mean()), statistic, p_value, n, lags)


def dm_table(
    forecasts: pd.DataFrame, horizon: int = 1, loss: str = "qlike"
) -> pd.DataFrame:
    """Diebold-Mariano test for every pair of models.

    Losses are averaged across assets on each date first. Asset losses on the same day
    are strongly correlated, so counting them as independent would overstate
    significance. `p_holm` adjusts for testing several pairs at once.
    """
    daily = observation_losses(forecasts, loss).groupby(level="date").mean()
    rows = []
    for a, b in combinations(daily.columns, 2):
        result = diebold_mariano(daily[a], daily[b], horizon)
        winner = a if result.mean_difference < 0 else b
        rows.append(
            (a, b, result.mean_difference, result.statistic, result.p_value, winner)
        )
    table = pd.DataFrame(
        rows,
        columns=["model_a", "model_b", "mean_diff", "dm_stat", "p_value", "lower_loss"],
    )
    # Holm: multiply the i-th smallest p by (m - i), then enforce monotonicity.
    order = np.argsort(table["p_value"].to_numpy())
    m = len(table)
    adjusted = np.maximum.accumulate(
        table["p_value"].to_numpy()[order] * (m - np.arange(m))
    )
    p_holm = np.empty(m)
    p_holm[order] = np.minimum(adjusted, 1.0)
    table.insert(5, "p_holm", p_holm)
    return table
