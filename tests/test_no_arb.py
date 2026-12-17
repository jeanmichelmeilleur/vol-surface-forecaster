"""SVI calibration, and butterfly and calendar no-arbitrage diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.black_scholes import bs_price
from src.svi import (
    SVIParams,
    check_butterfly_arbitrage,
    check_calendar_arbitrage,
    check_parameter_bounds,
    covering_grid,
    fit_svi_slice,
    fit_svi_surface,
    g_function,
)

CLEAN = SVIParams(a=0.01, b=0.10, rho=-0.5, m=0.02, sigma=0.15)
# Axel Vogt's example from Gatheral & Jacquier (2014): passes every parameter bound,
# yet has negative density around k = 0.8.
VOGT = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
K = np.linspace(-0.4, 0.3, 41)


def flat(w: float) -> SVIParams:
    """A slice with constant total variance w."""
    return SVIParams(w, 0.0, 0.0, 0.0, 0.1)


def test_derivatives_match_finite_differences() -> None:
    k, h = np.linspace(-1, 1, 41), 1e-4
    w = CLEAN.total_variance
    first, second = CLEAN.derivatives(k)
    np.testing.assert_allclose(first, (w(k + h) - w(k - h)) / (2 * h), atol=1e-7)
    np.testing.assert_allclose(
        second, (w(k + h) - 2 * w(k) + w(k - h)) / h**2, atol=1e-6
    )


def test_min_variance_is_the_minimum() -> None:
    dense = CLEAN.total_variance(np.linspace(-2, 2, 400_001))
    assert CLEAN.min_variance == pytest.approx(dense.min(), abs=1e-10)


def test_flat_smile_has_unit_g() -> None:
    np.testing.assert_allclose(g_function(flat(0.04), K), 1.0)


@pytest.mark.parametrize("params", [CLEAN, VOGT])
def test_g_equals_density_from_option_prices(params: SVIParams) -> None:
    """Breeden-Litzenberger: d2C/dK2 = g(k) n(d2) / (K sqrt(w)), from prices alone."""
    k = np.linspace(-0.5, 1.2, 35)
    strike, h = np.exp(k), 1e-4

    def call(x: np.ndarray) -> np.ndarray:
        vol = np.sqrt(params.total_variance(np.log(x)))
        return bs_price(1.0, x, 1.0, 0.0, vol, True)

    density = (call(strike + h) - 2 * call(strike) + call(strike - h)) / h**2
    w = params.total_variance(k)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    normal = np.exp(-(d2**2) / 2) / np.sqrt(2 * np.pi)
    expected = g_function(params, k) * normal / (strike * np.sqrt(w))
    np.testing.assert_allclose(density, expected, atol=1e-5)


def test_clean_slice_passes_butterfly() -> None:
    report = check_butterfly_arbitrage(CLEAN)
    assert report.is_arbitrage_free
    assert report.n_violations == 0
    assert report.violation_k.size == 0
    assert report.min_g > 0


def test_vogt_slice_fails_butterfly_despite_valid_bounds() -> None:
    report = check_butterfly_arbitrage(VOGT)
    assert report.failed_bounds == []
    assert not report.is_arbitrage_free
    assert report.n_violations == report.violation_k.size == report.violation_g.size > 0
    assert np.all(report.violation_g < 0)
    # The density -- second strike derivative of call prices -- changes sign at
    # k = 0.642408 and 1.256913, computed without using g.
    left, right = report.violation_k.min(), report.violation_k.max()
    assert left == pytest.approx(0.643)
    assert right == pytest.approx(1.256)
    assert left < report.argmin_k < right
    assert report.n_violations == round((right - left) / 0.001) + 1


@pytest.mark.parametrize(
    ("params", "condition"),
    [
        (SVIParams(0.04, -0.1, 0.0, 0.0, 0.1), "b >= 0"),
        (SVIParams(0.04, 0.1, -1.0, 0.0, 0.1), "|rho| < 1"),
        (SVIParams(0.04, 0.1, 0.0, 0.0, 0.0), "sigma > 0"),
        (SVIParams(-0.05, 0.1, 0.0, 0.0, 0.1), "a + b sigma sqrt(1 - rho^2) >= 0"),
        (SVIParams(0.04, 1.5, -0.5, 0.0, 0.1), "b (1 + |rho|) <= 2"),
    ],
)
def test_each_parameter_bound_is_reported(params: SVIParams, condition: str) -> None:
    failed = [c.condition for c in check_parameter_bounds(params) if not c.satisfied]
    assert failed == [condition]


def test_lee_bound_is_two_not_four() -> None:
    """A wing slope of 2.5 satisfies <= 4 but has g -> 1/4 - s^2/16 < 0."""
    steep = SVIParams(a=0.04, b=2.5, rho=0.0, m=0.0, sigma=0.1)
    far = float(g_function(steep, 1e6))
    assert far == pytest.approx(0.25 - 2.5**2 / 16, abs=1e-4)
    assert far < 0
    assert check_butterfly_arbitrage(steep).failed_bounds == ["b (1 + |rho|) <= 2"]


def test_negative_variance_counts_as_violation() -> None:
    report = check_butterfly_arbitrage(SVIParams(-0.05, 0.1, 0.0, 0.0, 0.1), [0.0])
    assert report.n_violations == 1
    assert report.min_g == -np.inf


def test_calendar_passes_when_variance_grows() -> None:
    later = SVIParams(0.02, 0.10, -0.5, 0.02, 0.15)
    report = check_calendar_arbitrage({0.25: CLEAN, 0.5: later})
    assert report.is_arbitrage_free
    assert report.n_pairs == 1
    assert report.violations.empty and report.by_pair().empty


def test_calendar_locates_crossing() -> None:
    """w_near = 0.04 against w_far = 0.03 + 0.1 |k| violates exactly for |k| < 0.1."""
    vee = SVIParams(0.03, 0.1, 0.0, 0.0, 1e-9)
    grid = np.linspace(-0.5, 0.5, 1001)
    # Given out of order on purpose.
    report = check_calendar_arbitrage({0.5: vee, 0.25: flat(0.04)}, grid)
    expected = grid[np.abs(grid) < 0.1 - 1e-6]
    assert report.n_violations == expected.size
    np.testing.assert_allclose(report.violations["k"], expected)
    worst = report.violations.loc[report.violations["deficit"].idxmax()]
    assert worst["k"] == pytest.approx(0.0, abs=1e-9)
    assert worst["deficit"] == pytest.approx(0.01, abs=1e-6)
    pair = report.by_pair()[["T_near", "T_far", "n"]].iloc[0].tolist()
    assert pair == [0.25, 0.5, expected.size]


def test_calendar_identifies_the_offending_pair() -> None:
    report = check_calendar_arbitrage(
        {0.1: flat(0.01), 0.2: flat(0.03), 0.3: flat(0.02), 0.4: flat(0.04)}, K
    )
    assert report.n_pairs == 3
    assert report.n_violations == K.size
    pairs = set(zip(report.violations["T_near"], report.violations["T_far"]))
    assert pairs == {(0.2, 0.3)}


@pytest.mark.parametrize("T", [0.02, 0.5, 2.0])
def test_fit_recovers_exact_parameters(T: float) -> None:
    scale = T / 0.5
    truth = SVIParams(0.01 * scale, 0.1 * scale, -0.5, 0.02, 0.15)
    fit = fit_svi_slice(K, truth.implied_vol(K, T), T)
    assert fit.rmse_iv < 1e-6
    assert fit.butterfly.is_arbitrage_free
    for name in ("a", "b", "rho", "m", "sigma"):
        actual, wanted = getattr(fit.params, name), getattr(truth, name)
        assert actual == pytest.approx(wanted, abs=2e-3), name


def test_fit_is_robust_to_noise() -> None:
    rng = np.random.default_rng(1)
    iv = CLEAN.implied_vol(K, 0.5) + rng.normal(0, 0.002, K.size)
    fit = fit_svi_slice(K, iv, 0.5)
    assert fit.rmse_iv < 0.003
    assert fit.butterfly.is_arbitrage_free


def test_fit_to_arbitrageable_data_is_arbitrage_free() -> None:
    """Calibrating to the Vogt smile must give up some fit to restore g >= 0."""
    k = np.linspace(-1.0, 1.4, 61)
    fit = fit_svi_slice(k, VOGT.implied_vol(k, 1.0), 1.0)
    assert fit.butterfly.is_arbitrage_free
    assert 1e-5 < fit.rmse_iv < 0.02


def test_butterfly_grid_covers_every_quoted_strike() -> None:
    grid = covering_grid([-2.7, 0.7])
    assert np.all(np.diff(grid) > 0)
    assert (grid[0], grid[-1]) == pytest.approx((-50.0, 50.0))
    dense = grid[(grid >= -3.2 - 1e-9) & (grid <= 1.5 + 1e-9)]
    assert dense[0] == pytest.approx(-3.2) and dense[-1] == pytest.approx(1.5)
    assert np.diff(dense).max() <= 1e-3 + 1e-12


def test_fit_controls_wing_beyond_the_data() -> None:
    """Regression: g was not penalized at the grid edge, so it went negative there."""
    k = np.linspace(-1.0, 0.9, 61)  # the Vogt violations run on past the last quote
    fit = fit_svi_slice(k, VOGT.implied_vol(k, 1.0), 1.0)
    wide = check_butterfly_arbitrage(fit.params, np.linspace(-20, 20, 80_001))
    assert fit.butterfly.is_arbitrage_free
    assert wide.is_arbitrage_free


def crossing_quotes() -> pd.DataFrame:
    """Two expiries whose smiles cross: the later one has lower variance for k < 0."""
    near, far = CLEAN, SVIParams(0.015, 0.05, 0.0, 0.0, 0.15)
    return pd.concat(
        pd.DataFrame({"T": T, "k": K, "iv": p.implied_vol(K, T), "iv_spread": 0.01})
        for T, p in [(0.25, near), (0.30, far)]
    )


def test_independent_fits_keep_the_crossing() -> None:
    fits = fit_svi_surface(crossing_quotes(), calendar=False)
    report = check_calendar_arbitrage({T: f.params for T, f in fits.items()}, K)
    assert report.n_violations > 0
    assert max(f.rmse_iv for f in fits.values()) < 1e-5


def test_calendar_penalty_removes_the_crossing() -> None:
    """No crossing is left even far outside the quotes, and butterfly still holds."""
    fits = fit_svi_surface(crossing_quotes())
    wide = np.linspace(-20, 20, 80_001)
    report = check_calendar_arbitrage({T: f.params for T, f in fits.items()}, wide)
    assert report.is_arbitrage_free
    for fit in fits.values():
        assert check_butterfly_arbitrage(fit.params, wide).is_arbitrage_free
    assert fits[0.25].rmse_iv < 1e-5  # the first slice is unaffected
    # No crossing-free curve can beat the upper envelope of the two smiles. The fit
    # should come close to that limit.
    target = crossing_quotes().query("T == 0.30")["iv"].to_numpy()
    envelope = np.maximum(target, CLEAN.implied_vol(K, 0.30))
    best_possible = float(np.sqrt(np.mean((envelope - target) ** 2)))
    assert best_possible <= fits[0.30].rmse_iv < 1.1 * best_possible


def test_calendar_penalty_is_free_when_not_needed() -> None:
    later = SVIParams(0.02, 0.10, -0.5, 0.02, 0.15)
    fit = fit_svi_slice(K, later.implied_vol(K, 0.5), 0.5, previous=CLEAN)
    assert fit.rmse_iv < 1e-6


def test_weights_pull_the_fit() -> None:
    """A downweighted outlier barely moves the curve."""
    iv = CLEAN.implied_vol(K, 0.5)
    iv[0] += 0.05
    light = np.ones_like(K)
    light[0] = 1e-3
    fit = fit_svi_slice(K, iv, 0.5, weights=light)
    np.testing.assert_allclose(fit.params.implied_vol(K[1:], 0.5), iv[1:], atol=1e-4)


def test_fit_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least 5"):
        fit_svi_slice(K[:4], np.full(4, 0.2), 0.5)
    with pytest.raises(ValueError, match="finite"):
        fit_svi_slice(K, np.full(K.size, np.nan), 0.5)


def test_surface_fits_each_expiry_and_skips_thin_ones() -> None:
    later = SVIParams(0.02, 0.10, -0.5, 0.02, 0.15)
    frames = [
        pd.DataFrame({"T": T, "k": k, "iv": p.implied_vol(k, T), "iv_spread": 0.01})
        for T, p, k in [(0.5, later, K), (0.25, CLEAN, K), (1.0, later, K[:5])]
    ]
    fits = fit_svi_surface(pd.concat(frames))
    assert list(fits) == [0.25, 0.5]
    report = check_calendar_arbitrage({T: f.params for T, f in fits.items()}, K)
    assert report.is_arbitrage_free
