"""Model-free implied variance: density and Carr-Madan forms agree with closed forms."""

from __future__ import annotations

import numpy as np
import pytest

import src.vrp as v
from src.svi import SVIParams

FLAT = SVIParams(a=0.04 * 0.25, b=0.0, rho=0.0, m=0.0, sigma=0.1)  # 20% vol, T = 0.25
SKEWED = SVIParams(a=0.004, b=0.08, rho=-0.7, m=0.02, sigma=0.08)  # equity-like, T = 0.25


def test_flat_smile_gives_black_scholes_variance() -> None:
    assert v.variance_swap_from_density(FLAT, 0.25) == pytest.approx(0.04, rel=1e-6)
    assert v.variance_swap_carr_madan(FLAT, 0.25) == pytest.approx(0.04, rel=1e-6)


def test_density_is_a_martingale_density() -> None:
    moments = v.density_moments(SKEWED)
    assert moments["mass"] == pytest.approx(1.0, abs=1e-6)
    assert moments["mean_exp"] == pytest.approx(1.0, abs=1e-6)


def test_density_and_option_price_forms_agree_on_a_skewed_smile() -> None:
    a = v.variance_swap_from_density(SKEWED, 0.25)
    b = v.variance_swap_carr_madan(SKEWED, 0.25)
    assert a == pytest.approx(b, rel=1e-5)
    atm = SKEWED.total_variance(0.0) / 0.25
    assert a > atm  # negative skew: the variance swap exceeds ATM variance


def test_interpolation_is_exact_for_flat_term_structure_and_brackets() -> None:
    var, t1, t2 = v.interpolate_variance({20 / 365: 0.04, 40 / 365: 0.04, 60 / 365: 0.09})
    assert var == pytest.approx(0.04)
    assert (t1, t2) == (20 / 365, 40 / 365)
    var, *_ = v.interpolate_variance({20 / 365: 0.03, 40 / 365: 0.05})
    assert var == pytest.approx((0.5 * 20 * 0.03 + 0.5 * 40 * 0.05) / 30)  # total variance
    with pytest.raises(ValueError):
        v.interpolate_variance({40 / 365: 0.04, 60 / 365: 0.04})


def test_strike_density_integrates_to_one_and_prices_the_forward() -> None:
    strikes, q = v.strike_density(SKEWED, 500.0, v.GRID)
    trap = lambda y: float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(strikes)))
    assert trap(q) == pytest.approx(1.0, abs=1e-6)
    assert trap(q * strikes) == pytest.approx(500.0, rel=1e-6)


def test_forward_realized_variance_uses_the_next_h_returns_only() -> None:
    import pandas as pd

    close = pd.Series(np.exp(np.cumsum([0.0, 0.01, -0.02, 0.03, 0.0, 0.01])))
    rv = v.forward_realized_variance(close, horizon=2)
    assert rv.iloc[0] == pytest.approx(252 / 2 * (0.01**2 + 0.02**2))
    assert rv.iloc[1] == pytest.approx(252 / 2 * (0.02**2 + 0.03**2))
    assert rv.iloc[-2:].isna().all()


def test_newey_west_reduces_to_iid_without_lags_and_widens_for_overlap() -> None:
    import pandas as pd

    rng = np.random.default_rng(0)
    x = pd.Series(rng.standard_normal(5000))
    iid = v.newey_west_mean(x, 0)
    assert iid["se"] == pytest.approx(x.std(ddof=0) / np.sqrt(5000))
    overlapping = x.rolling(21).sum().dropna()
    assert v.newey_west_mean(overlapping, 21)["se"] > 3 * v.newey_west_mean(overlapping, 0)["se"]
