"""Surface interpolation, and a render check for every figure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import trapezoid

import src.plots as plots
from src.black_scholes import bs_price
from src.svi import SVIFit, SVIParams, fit_svi_surface, risk_neutral_density

RATE, FORWARD = 0.04, 100.0
K = np.linspace(-0.3, 0.2, 31)
SLICES = {
    0.1: SVIParams(0.002, 0.04, -0.5, 0.01, 0.10),
    0.5: SVIParams(0.010, 0.10, -0.5, 0.02, 0.15),
    1.0: SVIParams(0.025, 0.12, -0.5, 0.02, 0.20),
}


@pytest.fixture(scope="module")
def quotes() -> pd.DataFrame:
    frames = []
    for T, params in SLICES.items():
        strike, iv, is_call = FORWARD * np.exp(K), params.implied_vol(K, T), K >= 0
        mid = bs_price(FORWARD, strike, T, RATE, iv, is_call)
        frames.append(
            pd.DataFrame(
                {
                    "expiry": pd.Timestamp("2026-01-01") + pd.Timedelta(days=365 * T),
                    "T": T, "k": K, "strike": strike, "forward": FORWARD, "iv": iv,
                    "option_type": np.where(is_call, "call", "put"),
                    "bid": 0.98 * mid, "ask": 1.02 * mid, "iv_spread": 0.01,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def fits(quotes: pd.DataFrame) -> dict[float, SVIFit]:
    return fit_svi_surface(quotes)


@pytest.mark.parametrize("params", SLICES.values())
def test_density_integrates_to_one_with_martingale_mean(params: SVIParams) -> None:
    k = np.linspace(-6, 4, 200_001)
    density = risk_neutral_density(params, k)
    assert np.all(density >= 0)
    assert trapezoid(density, k) == pytest.approx(1.0, abs=2e-3)
    assert trapezoid(np.exp(k) * density, k) == pytest.approx(1.0, abs=2e-3)


def test_bid_ask_vols_bracket_the_mid(quotes: pd.DataFrame) -> None:
    bid, ask = plots.bid_ask_vols(quotes, RATE)
    assert np.all(bid < quotes["iv"]) and np.all(ask > quotes["iv"])


def test_surface_matches_slices_at_fitted_maturities(fits: dict[float, SVIFit]) -> None:
    z = np.linspace(-1, 1, 9)
    grid = plots.surface_grid(fits, z, list(fits))
    for row, (T, fit) in zip(grid, fits.items()):
        k = z * np.sqrt(fit.params.total_variance(0.0))
        np.testing.assert_allclose(row, fit.params.implied_vol(k, T))
    with pytest.raises(ValueError):
        plots.surface_grid(fits, z, [5.0])


def test_every_figure_renders(
    quotes: pd.DataFrame, fits: dict[float, SVIFit], tmp_path: Path
) -> None:
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=300), ["SPY", "QQQ"]],
        names=["date", "ticker"],
    )
    columns = ["realized", "EWMA", *plots.MODEL_COLORS]
    forecasts = pd.DataFrame(
        1e-4 * np.exp(rng.normal(0, 0.3, (600, len(columns)))), index=index, columns=columns
    )
    figures = {
        "smiles": plots.plot_smiles(quotes, fits, RATE),
        "density": plots.plot_density(fits),
        "surface": plots.plot_surface(fits),
        "forecasts": plots.plot_forecasts(forecasts),
    }
    for name, figure in figures.items():
        assert plots.save_figure(figure, tmp_path / "out" / f"{name}.png", 60).stat().st_size
