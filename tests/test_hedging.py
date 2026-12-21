"""Delta-hedged straddle P&L follows the Ito Gamma-weighted variance spread."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.hedging as hd


def gbm(n: int, sigma: float, dt: float, seed: int, r: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
    return 100 * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))


def test_pnl_vanishes_when_realized_equals_implied_with_fine_hedging() -> None:
    dt = (21 / 252) / 4000
    pnls = [hd.hedged_short_straddle(gbm(4000, 0.2, dt, s, 0.03), 0.2, 0.03, dt)["pnl"]
            for s in range(20)]
    assert abs(np.mean(pnls)) < 5e-4 and np.std(pnls) < 2e-3  # premium is ~4.6% of spot


def test_seller_earns_when_realized_is_below_implied() -> None:
    dt = (21 / 252) / 2000
    out = hd.hedged_short_straddle(gbm(2000, 0.10, dt, 1), 0.20, 0.0, dt)
    assert out["pnl"] > 0.01
    assert out["pnl"] == pytest.approx(out["ito"], rel=0.05)


def test_daily_hedged_pnl_tracks_the_ito_term() -> None:
    results = [hd.hedged_short_straddle(gbm(21, vol, hd.DT, s), 0.2, 0.02)
               for s, vol in enumerate(np.linspace(0.08, 0.40, 60))]
    pnl = np.array([x["pnl"] for x in results]); ito = np.array([x["ito"] for x in results])
    assert np.corrcoef(pnl, ito)[0, 1] > 0.95
    assert np.mean(np.abs(pnl - ito)) < 0.25 * np.mean(np.abs(pnl))


def test_premium_matches_at_the_money_forward_approximation() -> None:
    out = hd.hedged_short_straddle(np.full(22, 100.0), 0.2, 0.0)
    T = 21 / 252
    assert out["premium"] == pytest.approx(2 * 0.2 * np.sqrt(T / (2 * np.pi)), rel=0.01)
    assert out["realized_vol"] == 0.0 and out["pnl"] == pytest.approx(out["premium"], rel=1e-9)


def test_history_enters_every_tenor_days_without_overlap() -> None:
    idx = pd.bdate_range("2020-01-01", periods=100)
    spot = pd.Series(gbm(99, 0.2, hd.DT, 3), index=idx)
    trades = hd.straddle_history(spot, pd.Series(0.2, idx), pd.Series(0.01, idx), tenor=21)
    assert list(trades.index) == list(idx[[0, 21, 42, 63]])
