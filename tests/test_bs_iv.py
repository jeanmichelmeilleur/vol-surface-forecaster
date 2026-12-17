"""Black-Scholes invariants, Greeks and implied volatility inversion."""

from __future__ import annotations

import numpy as np
import pytest

import src.black_scholes as bs
from src.black_scholes import IVStatus, bs_greeks, bs_price, implied_vol

K_GRID = np.linspace(50.0, 200.0, 61)
F, T, R = 100.0, 0.5, 0.04


@pytest.mark.parametrize("sigma", [0.01, 0.2, 1.5])
@pytest.mark.parametrize("t", [1 / 365, 0.5, 3.0])
def test_put_call_parity(sigma: float, t: float) -> None:
    call = bs_price(F, K_GRID, t, R, sigma, True)
    put = bs_price(F, K_GRID, t, R, sigma, False)
    np.testing.assert_allclose(call - put, np.exp(-R * t) * (F - K_GRID), atol=1e-11)


def test_reference_value() -> None:
    """Hull's textbook example: S=42, K=40, r=10%, sigma=20%, T=0.5."""
    forward = 42.0 * np.exp(0.1 * 0.5)
    assert bs_price(forward, 40.0, 0.5, 0.1, 0.2, True) == pytest.approx(4.76, abs=5e-3)
    assert bs_price(forward, 40.0, 0.5, 0.1, 0.2, False) == pytest.approx(0.81, abs=5e-3)


@pytest.mark.parametrize("is_call", [True, False])
def test_price_respects_arbitrage_bounds(is_call: bool) -> None:
    df = np.exp(-R * T)
    price = bs_price(F, K_GRID, T, R, 0.4, is_call)
    intrinsic = df * np.maximum((F - K_GRID) * (1 if is_call else -1), 0.0)
    upper = df * (F if is_call else K_GRID)
    assert np.all(price >= intrinsic - 1e-12)
    assert np.all(price <= upper)


def test_price_monotone_and_convex_in_strike() -> None:
    call = bs_price(F, K_GRID, T, R, 0.3, True)
    assert np.all(np.diff(call) < 0)
    assert np.all(np.diff(call, 2) > 0)


def test_zero_vol_and_zero_maturity_give_intrinsic() -> None:
    expected = np.maximum(F - K_GRID, 0.0)
    np.testing.assert_allclose(bs_price(F, K_GRID, 0.0, R, 0.3, True), expected)
    np.testing.assert_allclose(
        bs_price(F, K_GRID, T, R, 0.0, True), np.exp(-R * T) * expected
    )


def test_invalid_pricing_inputs_raise() -> None:
    with pytest.raises(ValueError):
        bs_price(-1.0, 100.0, 1.0, 0.0, 0.2, True)
    with pytest.raises(ValueError):
        bs_greeks(100.0, 100.0, 0.0, 0.0, 0.2, True)


@pytest.mark.parametrize("is_call", [True, False])
def test_greeks_match_finite_differences(is_call: bool) -> None:
    S, q, sigma = 100.0, 0.015, 0.25
    K = np.linspace(70.0, 140.0, 15)

    def price(s: float = S, t: float = T, v: float = sigma) -> np.ndarray:
        return bs_price(s * np.exp((R - q) * t), K, t, R, v, is_call)

    greeks = bs_greeks(S, K, T, R, sigma, is_call, q)
    h = 1e-2
    delta = (price(s=S + h) - price(s=S - h)) / (2 * h)
    gamma = (price(s=S + h) - 2 * price() + price(s=S - h)) / h**2
    e = 1e-5
    vega = (price(v=sigma + e) - price(v=sigma - e)) / (2 * e)
    theta = -(price(t=T + e) - price(t=T - e)) / (2 * e)
    np.testing.assert_allclose(greeks.delta, delta, atol=1e-7)
    np.testing.assert_allclose(greeks.gamma, gamma, atol=1e-7)
    np.testing.assert_allclose(greeks.vega, vega, atol=1e-5)
    np.testing.assert_allclose(greeks.theta, theta, atol=1e-5)


def test_greeks_satisfy_black_scholes_pde() -> None:
    S, q, sigma = 100.0, 0.02, 0.3
    g = bs_greeks(S, K_GRID, T, R, sigma, True, q)
    price = bs_price(S * np.exp((R - q) * T), K_GRID, T, R, sigma, True)
    residual = (
        g.theta + 0.5 * sigma**2 * S**2 * g.gamma + (R - q) * S * g.delta - R * price
    )
    np.testing.assert_allclose(residual, 0.0, atol=1e-11)


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8, 3.0])
@pytest.mark.parametrize("t", [1 / 365, 0.1, 2.0])
def test_iv_round_trip_otm(sigma: float, t: float) -> None:
    """OTM options keep full precision, so sigma is recovered almost exactly."""
    k = np.linspace(-4.0, 4.0, 41) * sigma * np.sqrt(t)
    strikes = F * np.exp(k)
    is_call = strikes >= F
    result = implied_vol(
        bs_price(F, strikes, t, R, sigma, is_call), F, strikes, t, R, is_call
    )
    assert np.all(result.valid)
    np.testing.assert_allclose(result.iv, sigma, rtol=1e-8)


@pytest.mark.parametrize("is_call", [True, False])
def test_iv_round_trip_itm_and_otm(is_call: bool) -> None:
    strikes = np.linspace(70.0, 140.0, 29)
    result = implied_vol(
        bs_price(F, strikes, T, R, 0.25, is_call), F, strikes, T, R, is_call
    )
    assert np.all(result.valid)
    np.testing.assert_allclose(result.iv, 0.25, rtol=1e-8)


def test_iv_reprices_input() -> None:
    rng = np.random.default_rng(0)
    strikes = rng.uniform(80, 125, 500)
    sigma = rng.uniform(0.08, 1.0, 500)
    t = rng.uniform(0.02, 2.0, 500)
    price = bs_price(F, strikes, t, R, sigma, strikes >= F)
    result = implied_vol(price, F, strikes, t, R, strikes >= F)
    good = result.valid
    assert good.mean() > 0.95
    np.testing.assert_allclose(
        bs_price(F, strikes, t, R, np.nan_to_num(result.iv), strikes >= F),
        price,
        atol=1e-9,
    )


def test_brent_fallback_agrees_with_newton() -> None:
    """Allowing no Newton steps sends every point through Brent."""
    strikes = np.linspace(70.0, 140.0, 15)
    price = bs_price(F, strikes, T, R, 0.3, strikes >= F)
    result = implied_vol(price, F, strikes, T, R, strikes >= F, max_iter=0)
    assert np.all(result.status == IVStatus.BRENT)
    np.testing.assert_allclose(result.iv, 0.3, rtol=1e-8)


def test_brent_takes_over_when_newton_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bs, "_pdf", lambda x: np.zeros_like(x))  # vega = 0
    price = bs_price(F, 110.0, T, R, 0.3, True)
    result = implied_vol(price, F, 110.0, T, R, True)
    assert result.status == IVStatus.BRENT
    assert result.iv == pytest.approx(0.3, rel=1e-8)


def test_zero_extrinsic_value_gives_zero_vol() -> None:
    df = np.exp(-R * T)
    result = implied_vol([0.0, df * 20.0], F, [120.0, 80.0], T, R, True)
    assert np.all(result.status == IVStatus.ZERO_EXTRINSIC)
    np.testing.assert_array_equal(result.iv, 0.0)


def test_bad_points_are_flagged_and_isolated() -> None:
    """Bad quotes get their own status and leave their neighbours untouched."""
    good = float(bs_price(F, 105.0, T, R, 0.2, True))
    price = [good, 5.0, 150.0, np.nan, good]
    strikes = [105.0, 80.0, 105.0, 105.0, 105.0]
    result = implied_vol(price, F, strikes, T, R, True)
    assert result.status.tolist() == [
        IVStatus.NEWTON,
        IVStatus.BELOW_INTRINSIC,
        IVStatus.ABOVE_MAXIMUM,
        IVStatus.INVALID_INPUT,
        IVStatus.NEWTON,
    ]
    np.testing.assert_allclose(result.iv[[0, 4]], 0.2, rtol=1e-8)
    assert np.all(np.isnan(result.iv[1:4]))
    assert sum(result.counts().values()) == 5


def test_expired_option_is_invalid_input() -> None:
    assert implied_vol(1.0, F, 100.0, 0.0, R, True).status == IVStatus.INVALID_INPUT


def test_tiny_maturity_round_trip() -> None:
    t = 1.0 / (365 * 24 * 60)  # one minute
    strikes = F * np.exp(np.linspace(-3, 3, 13) * 0.2 * np.sqrt(t))
    price = bs_price(F, strikes, t, R, 0.2, strikes >= F)
    result = implied_vol(price, F, strikes, t, R, strikes >= F)
    assert np.all(result.valid)
    np.testing.assert_allclose(result.iv, 0.2, rtol=1e-6)


def test_vol_beyond_bracket_is_not_converged() -> None:
    price = bs_price(F, 100.0, 0.01, 0.0, 15.0, True)
    result = implied_vol(price, F, 100.0, 0.01, 0.0, True)
    assert result.status == IVStatus.NOT_CONVERGED


def test_scalar_and_broadcast_shapes() -> None:
    assert implied_vol(5.0, F, 100.0, T, R, True).iv.shape == ()
    grid = implied_vol(np.full((3, 1), 5.0), F, np.array([95.0, 100.0]), T, R, False)
    assert grid.iv.shape == (3, 2)
