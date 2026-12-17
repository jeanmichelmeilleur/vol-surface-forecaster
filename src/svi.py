"""Raw SVI calibration and static no-arbitrage diagnostics.

Raw SVI gives total implied variance in log-moneyness k = ln(K / F):

    w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)),    w = IV^2 T

The risk-neutral density is proportional to Gatheral's g(k), so a slice is free of
butterfly arbitrage only if g(k) >= 0 everywhere:

    g(k) = (1 - k w' / (2 w))^2 - (w'^2 / 4) (1/w + 1/4) + w'' / 2

In a wing with slope s, g tends to 1/4 - s^2/16. The wings therefore need s <= 2,
which is Lee's moment bound: b (1 + |rho|) <= 2.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import OptimizeResult, least_squares

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

LEE_SLOPE_BOUND = 2.0
DEFAULT_K_GRID: FloatArray = np.linspace(-1.5, 1.5, 3001)


@dataclass(frozen=True)
class SVIParams:
    """Raw SVI parameters. Values are not validated, so bad slices can be diagnosed."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def total_variance(self, k: ArrayLike) -> FloatArray:
        """w(k)."""
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def derivatives(self, k: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """w'(k) and w''(k)."""
        x = np.asarray(k, dtype=float) - self.m
        root = np.sqrt(x * x + self.sigma**2)
        return self.b * (self.rho + x / root), self.b * self.sigma**2 / root**3

    def implied_vol(self, k: ArrayLike, T: float) -> FloatArray:
        """Annualized implied volatility sqrt(w / T)."""
        return np.sqrt(self.total_variance(k) / T)

    @property
    def min_variance(self) -> float:
        """Minimum of w(k): a + b sigma sqrt(1 - rho^2)."""
        return self.a + self.b * self.sigma * float(np.sqrt(max(1 - self.rho**2, 0.0)))


def g_function(params: SVIParams, k: ArrayLike) -> FloatArray:
    """Gatheral's g(k). Returns -inf where w(k) <= 0, which is itself inadmissible."""
    k_ = np.asarray(k, dtype=float)
    w = params.total_variance(k_)
    with np.errstate(divide="ignore", invalid="ignore"):
        w1, w2 = params.derivatives(k_)
        g = (1 - k_ * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2
    return np.where(w > 0, g, -np.inf)


def risk_neutral_density(params: SVIParams, k: ArrayLike) -> FloatArray:
    """Density of ln(S_T / F) under the risk-neutral measure.

    p(k) = g(k) / sqrt(2 pi w) * exp(-d2^2 / 2),    d2 = -k / sqrt(w) - sqrt(w) / 2
    """
    k_ = np.asarray(k, dtype=float)
    root = np.sqrt(params.total_variance(k_))
    d2 = -k_ / root - root / 2
    return g_function(params, k_) * np.exp(-(d2**2) / 2) / (np.sqrt(2 * np.pi) * root)


# --------------------------------------------------------------------- diagnostics


@dataclass(frozen=True)
class BoundCheck:
    """One parameter condition: its current value and whether it holds."""

    condition: str
    value: float
    satisfied: bool


def check_parameter_bounds(params: SVIParams, tol: float = 1e-12) -> list[BoundCheck]:
    """Evaluate each parameter condition.

    The last one (<= 4) is weaker than Lee's bound and is listed for reference.
    """
    slope = params.b * (1 + abs(params.rho))
    floor = params.min_variance
    return [
        BoundCheck("b >= 0", params.b, params.b >= 0),
        BoundCheck("|rho| < 1", abs(params.rho), abs(params.rho) < 1),
        BoundCheck("sigma > 0", params.sigma, params.sigma > 0),
        BoundCheck("a + b sigma sqrt(1 - rho^2) >= 0", floor, floor >= -tol),
        BoundCheck("b (1 + |rho|) <= 2", slope, slope <= LEE_SLOPE_BOUND + tol),
        BoundCheck("b (1 + |rho|) <= 4", slope, slope <= 4 + tol),
    ]


@dataclass(frozen=True)
class ButterflyReport:
    """Butterfly diagnostics for one slice.

    The grid results and the parameter bounds are separate evidence: a slice can pass
    on a finite grid and still break the Lee bound further out.
    """

    n_violations: int
    violation_k: FloatArray
    violation_g: FloatArray
    min_g: float
    argmin_k: float
    bounds: list[BoundCheck]

    @property
    def failed_bounds(self) -> list[str]:
        return [b.condition for b in self.bounds if not b.satisfied]

    @property
    def is_arbitrage_free(self) -> bool:
        return self.n_violations == 0 and not self.failed_bounds


def check_butterfly_arbitrage(
    params: SVIParams, k_grid: ArrayLike = DEFAULT_K_GRID, *, tol: float = 1e-10
) -> ButterflyReport:
    """Find every grid point where g(k) < -tol, and evaluate the parameter bounds."""
    k = np.asarray(k_grid, dtype=float)
    g = g_function(params, k)
    bad = ~(g >= -tol)  # also catches NaN
    worst = int(np.argmin(np.where(np.isnan(g), -np.inf, g)))
    return ButterflyReport(
        n_violations=int(bad.sum()),
        violation_k=k[bad],
        violation_g=g[bad],
        min_g=float(g[worst]),
        argmin_k=float(k[worst]),
        bounds=check_parameter_bounds(params),
    )


@dataclass(frozen=True)
class CalendarReport:
    """Calendar diagnostics.

    `violations` has one row per offending (expiry pair, k) with columns T_near, T_far,
    k, w_near, w_far and deficit = w_near - w_far > 0.
    """

    n_violations: int
    violations: pd.DataFrame
    n_pairs: int

    @property
    def is_arbitrage_free(self) -> bool:
        return self.n_violations == 0

    def by_pair(self) -> pd.DataFrame:
        """Count, k range and worst deficit for each offending expiry pair."""
        return self.violations.groupby(["T_near", "T_far"], as_index=False).agg(
            n=("k", "size"),
            k_min=("k", "min"),
            k_max=("k", "max"),
            max_deficit=("deficit", "max"),
        )


def check_calendar_arbitrage(
    slices: Mapping[float, SVIParams],
    k_grid: ArrayLike = DEFAULT_K_GRID,
    *,
    tol: float = 1e-10,
) -> CalendarReport:
    """Find every (expiry pair, k) where w(k, T_far) < w(k, T_near) - tol.

    `slices` maps T to its parameters, in any order. Adjacent expiries are compared.
    """
    k = np.asarray(k_grid, dtype=float)
    maturities = sorted(slices)
    columns = ["T_near", "T_far", "k", "w_near", "w_far", "deficit"]
    rows = []
    for near, far in zip(maturities, maturities[1:]):
        w_near, w_far = slices[near].total_variance(k), slices[far].total_variance(k)
        bad = ~(w_far >= w_near - tol)
        if bad.any():
            data = (near, far, k[bad], w_near[bad], w_far[bad], (w_near - w_far)[bad])
            rows.append(pd.DataFrame(dict(zip(columns, data))))
    table = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=columns, dtype=float)
    )
    return CalendarReport(len(table), table, max(len(maturities) - 1, 0))


# --------------------------------------------------------------------- calibration


@dataclass(frozen=True)
class SVIFit:
    """A calibrated slice. `rmse_iv` is unweighted, in vol units (0.01 = 1 point)."""

    params: SVIParams
    T: float
    n_points: int
    k_min: float
    k_max: float
    rmse_iv: float
    max_error_iv: float
    butterfly: ButterflyReport


def covering_grid(k: ArrayLike, pad: float = 0.5, step: float = 1e-3) -> FloatArray:
    """Dense grid over [-1.5, 1.5] and every quoted k plus `pad`, with sparse tails.

    Long-dated SPY puts are quoted far below k = -1.5, so a fixed grid would leave
    quoted strikes unchecked. The tails run geometrically to |k| = 50, where g has
    reached its wing limit, so violations just outside the dense part are seen too.
    """
    k_ = np.asarray(k, dtype=float)
    lo = min(float(DEFAULT_K_GRID[0]), float(k_.min()) - pad)
    hi = max(float(DEFAULT_K_GRID[-1]), float(k_.max()) + pad)
    dense = np.linspace(lo, hi, int(np.ceil((hi - lo) / step)) + 1)
    left, right = -np.geomspace(-lo, 50.0, 400)[:0:-1], np.geomspace(hi, 50.0, 400)[1:]
    return np.concatenate([left, dense, right])


def _unpack(theta: FloatArray) -> SVIParams:
    """Map (w_min, left slope, right slope, m, sigma) to raw SVI.

    With left = b (1 - rho) and right = b (1 + rho), the conditions b >= 0, |rho| < 1,
    w >= 0 and Lee's bound all become simple box constraints:
    w_min >= 0 and 0 < left, right <= 2.
    """
    w_min, left, right, m, sigma = (float(x) for x in theta)
    b = 0.5 * (left + right)
    return SVIParams(
        a=w_min - sigma * float(np.sqrt(left * right)),
        b=b,
        rho=(right - left) / (2 * b),
        m=m,
        sigma=sigma,
    )


def _linear_start(
    k: FloatArray, w: FloatArray, weights: FloatArray, m: float, sigma: float
) -> FloatArray:
    """Best unconstrained start for fixed (m, sigma), where w is linear in the rest."""
    x = k - m
    design = np.column_stack([np.ones_like(x), x, np.sqrt(x * x + sigma**2)])
    coef, *_ = np.linalg.lstsq(design * weights[:, None], w * weights, rcond=None)
    a, b_rho, b = coef
    left, right = np.clip([b - b_rho, b + b_rho], 1e-4, LEE_SLOPE_BOUND)
    return np.array([a + sigma * np.sqrt(left * right), left, right, m, sigma])


def fit_svi_slice(
    k: ArrayLike,
    iv: ArrayLike,
    T: float,
    *,
    weights: ArrayLike | None = None,
    k_grid: ArrayLike | None = None,
    min_g: float = 1e-3,
    previous: SVIParams | None = None,
) -> SVIFit:
    """Fit Raw SVI to one expiry by bounded, multi-start weighted least squares.

    Residuals are implied vol errors. Parameter conditions hold exactly through the
    parameterization in `_unpack`. Butterfly arbitrage is a penalty on g(k) < min_g,
    which is made stiffer until the dense-grid check passes. If `previous` is given,
    calendar arbitrage against it, w(k) < w_previous(k), is penalized the same way. If
    the checks never pass, the last fit is returned with a warning; the diagnostics
    list what remains.

    Parameters
    ----------
    weights
        Relative weight of each vol residual, e.g. 1 / bid-ask width. Default: equal.
    k_grid
        Grid for the arbitrage checks. Default: `covering_grid(k)`.
    previous
        The fitted slice of the next shorter expiry.
    """
    k_, iv_ = np.asarray(k, dtype=float), np.asarray(iv, dtype=float)
    weight = np.ones_like(k_) if weights is None else np.asarray(weights, dtype=float)
    if not k_.shape == iv_.shape == weight.shape or k_.ndim != 1:
        raise ValueError("k, iv and weights must be 1-D arrays of equal length")
    if not (np.isfinite(k_).all() and np.isfinite(iv_).all() and (iv_ > 0).all()):
        raise ValueError("k and iv must be finite, with iv > 0")
    if not (np.isfinite(weight).all() and (weight > 0).all()):
        raise ValueError("weights must be finite and positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if np.unique(k_).size < 5:
        raise ValueError("Raw SVI has 5 parameters and needs at least 5 strikes")

    weight = weight / np.sqrt(np.mean(weight**2))
    w = iv_**2 * T
    grid = covering_grid(k_) if k_grid is None else np.asarray(k_grid, dtype=float)
    lo, hi = float(k_.min()), float(k_.max())
    width = hi - lo
    # Penalize on a subset of the checked grid, always including its endpoints.
    penalty_grid = np.union1d(np.linspace(lo, hi, 101), np.append(grid[::5], grid[-1]))

    calendar_margin = 1e-4
    w_previous = None if previous is None else previous.total_variance(penalty_grid)

    lower = np.array([1e-10, 1e-6, 1e-6, lo - width, 1e-4])
    upper = np.array([2 * w.max(), LEE_SLOPE_BOUND, LEE_SLOPE_BOUND, hi + width, 5.0])
    margin = 1e-9 * (upper - lower)

    def residuals(theta: FloatArray, stiffness: float) -> FloatArray:
        params = _unpack(theta)
        model = np.sqrt(np.maximum(params.total_variance(k_), 0.0) / T)
        misfit = weight * (model - iv_) / np.sqrt(k_.size)
        shortfall = np.maximum(min_g - g_function(params, penalty_grid), 0.0)
        parts = [misfit, stiffness * np.minimum(shortfall, 1e3)]
        if previous is not None:
            # Relative, so the penalty is comparable at the money and in the wings.
            ratio = params.total_variance(penalty_grid) / w_previous
            parts.append(stiffness * np.maximum(1.0 + calendar_margin - ratio, 0.0))
        return np.concatenate(parts)

    def admissible(params: SVIParams, report: ButterflyReport) -> bool:
        if not report.is_arbitrage_free or previous is None:
            return report.is_arbitrage_free
        return check_calendar_arbitrage({0.0: previous, T: params}, grid).is_arbitrage_free

    def solve(start: FloatArray, stiffness: float) -> OptimizeResult:
        return least_squares(
            residuals,
            np.clip(start, lower + margin, upper - margin),
            bounds=(lower, upper),
            args=(stiffness,),
            x_scale=np.array([max(w.mean(), 1e-6), 0.1, 0.1, 0.1, 0.1]),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-14,
            max_nfev=400,
        )

    variance_weight = weight / np.sqrt(w)  # because dw = 2 sqrt(w T) d(iv)
    starts = [
        _linear_start(k_, w, variance_weight, m0, s0)
        for m0 in (float(k_[np.argmin(w)]), 0.0, lo + 0.75 * width)
        for s0 in (0.05 * width, 0.2 * width, 0.6 * width)
    ]
    stiffness = 0.1
    best = min((solve(x0, stiffness) for x0 in starts), key=lambda s: s.cost)
    report = check_butterfly_arbitrage(_unpack(best.x), grid)
    while not admissible(_unpack(best.x), report) and stiffness < 1e4:
        stiffness *= 10
        # Restart everywhere: following one solution can strand it in a local minimum.
        best = min((solve(x0, stiffness) for x0 in [best.x, *starts]), key=lambda s: s.cost)
        report = check_butterfly_arbitrage(_unpack(best.x), grid)
    if not admissible(_unpack(best.x), report):
        logger.warning(
            "T=%.4f: fit still has arbitrage (%d butterfly violations, min g %.2e)",
            T, report.n_violations, report.min_g,
        )

    params = _unpack(best.x)
    error = params.implied_vol(k_, T) - iv_
    return SVIFit(
        params=params,
        T=T,
        n_points=k_.size,
        k_min=lo,
        k_max=hi,
        rmse_iv=float(np.sqrt(np.mean(error**2))),
        max_error_iv=float(np.abs(error).max()),
        butterfly=report,
    )


def fit_svi_surface(
    quotes: pd.DataFrame,
    *,
    min_points: int = 8,
    k_grid: ArrayLike | None = None,
    calendar: bool = True,
) -> dict[float, SVIFit]:
    """Fit each expiry of a composite OTM smile, shortest first. Keys are T.

    With `calendar=True` each slice is kept above the previous one in total variance.
    With `calendar=False` slices are independent, which fits closer but may cross.

    Residuals are weighted by 1 / iv_spread, floored at half the slice median so that
    a few penny-wide quotes cannot dominate. Slices with fewer than `min_points`
    strikes are logged and skipped.
    """
    fits: dict[float, SVIFit] = {}
    previous: SVIParams | None = None
    for T, group in quotes.groupby("T", sort=True):
        if len(group) < min_points:
            logger.warning("T=%.4f: %d strikes, need %d", T, len(group), min_points)
            continue
        spread = group["iv_spread"].to_numpy(dtype=float)
        weights = 1.0 / np.maximum(spread, max(0.5 * float(np.median(spread)), 1e-6))
        fits[float(T)] = fit_svi_slice(
            group["k"].to_numpy(),
            group["iv"].to_numpy(),
            float(T),
            weights=weights,
            k_grid=k_grid,
            previous=previous,
        )
        if calendar:
            previous = fits[float(T)].params
    return fits
