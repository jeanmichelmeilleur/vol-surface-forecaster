"""Forward estimation, filters and cache. No test here uses the network."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

import src.data_loader as dl
from src.black_scholes import bs_price
from src.forward import ForwardEstimationError, estimate_forward, estimate_forwards

RATE, SPOT, YIELD = 0.04, 100.0, 0.015
ASOF = pd.Timestamp("2026-01-05T15:00:00Z")
NEAR, FAR = pd.Timestamp("2026-02-20"), pd.Timestamp("2026-06-18")


def true_forward(T: float) -> float:
    return SPOT * float(np.exp((RATE - YIELD) * T))


def make_chain(expiries: tuple[pd.Timestamp, ...] = (NEAR, FAR)) -> pd.DataFrame:
    """A liquid chain priced at a known forward and a flat 20% vol."""
    strikes = np.arange(80.0, 121.0, 2.0)
    frames = []
    for expiry in expiries:
        T = dl.year_fraction(expiry, ASOF)
        for side in ("call", "put"):
            mid = bs_price(true_forward(T), strikes, T, RATE, 0.2, side == "call")
            frames.append(
                pd.DataFrame(
                    {
                        "expiry": expiry,
                        "T": T,
                        "option_type": side,
                        "strike": strikes,
                        "bid": 0.99 * mid,
                        "ask": 1.01 * mid,
                        "mid": mid,
                        "last_price": mid,
                        "volume": 100.0,
                        "open_interest": 500.0,
                        "last_trade": ASOF,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def make_snapshot() -> dl.OptionSnapshot:
    return dl.OptionSnapshot("TEST", ASOF, SPOT, RATE, make_chain())


def test_forward_recovers_truth_and_differs_from_spot() -> None:
    forwards = estimate_forwards(make_chain(), RATE)
    assert list(forwards) == [NEAR, FAR]
    for expiry, estimate in forwards.items():
        T = dl.year_fraction(expiry, ASOF)
        assert estimate.forward == pytest.approx(true_forward(T), abs=1e-9)
        assert abs(estimate.forward - SPOT) > 0.1
        assert estimate.dispersion < 1e-9
        assert len(estimate.strikes) == 6
        assert estimate.implied_yield(SPOT, RATE) == pytest.approx(YIELD, abs=1e-9)


def test_forward_prefers_tight_spreads() -> None:
    """A wide, mispriced near-ATM quote is left out of the average."""
    chain = make_chain((NEAR,))
    bad = (chain["strike"] == 100) & (chain["option_type"] == "call")
    chain.loc[bad, "mid"] += 0.5
    chain.loc[bad, "ask"] += 1.0
    estimate = estimate_forward(chain, RATE)
    assert 100.0 not in estimate.strikes
    assert estimate.forward == pytest.approx(
        true_forward(dl.year_fraction(NEAR, ASOF)), abs=1e-9
    )


def test_forward_needs_both_sides() -> None:
    chain = make_chain((NEAR,))
    calls = chain[chain["option_type"] == "call"]
    with pytest.raises(ForwardEstimationError):
        estimate_forward(calls, RATE)
    assert estimate_forwards(calls, RATE) == {}


def test_liquidity_filters_count_each_stage(caplog: pytest.LogCaptureFixture) -> None:
    chain = make_chain((NEAR,)).iloc[:10].copy()
    chain[["bid", "ask", "mid"]] = [1.0, 1.1, 1.05]
    chain.loc[0, "bid"] = 0.0
    chain.loc[0, "open_interest"] = 0.0  # fails two rules, counted once
    chain.loc[1, "bid"] = np.nan
    chain.loc[2, ["ask", "mid"]] = [2.0, 1.5]  # relative spread 0.67
    chain.loc[3, ["ask", "mid"]] = [0.9, 0.95]  # crossed
    chain.loc[4, "open_interest"] = 9.0
    chain.loc[5, "open_interest"] = 10.0  # boundary: kept
    with caplog.at_level("INFO"):
        kept, stages = dl.apply_liquidity_filters(chain)
    counts = [(s.before, s.dropped, s.after) for s in stages]
    assert counts == [(10, 2, 8), (8, 2, 6), (6, 1, 5)]
    assert len(kept) == 5
    assert caplog.text.count("dropped") == 3


def test_spread_boundary_is_kept() -> None:
    chain = make_chain((NEAR,)).iloc[:1].copy()
    chain[["bid", "ask", "mid"]] = [0.75, 1.25, 1.0]  # exactly 0.50
    assert len(dl.apply_liquidity_filters(chain)[0]) == 1


def test_otm_selection_uses_forward_not_spot() -> None:
    """With F = 103, strike 102 must be a put although it is above spot."""
    chain = make_chain()
    kept, stages = dl.select_otm(chain, {NEAR: 103.0})
    assert stages[0].dropped == (chain["expiry"] == FAR).sum()
    puts, calls = (kept[kept["option_type"] == s] for s in ("put", "call"))
    assert puts["strike"].max() == 102.0
    assert calls["strike"].min() == 104.0
    assert not kept["strike"].duplicated().any()
    np.testing.assert_allclose(kept["k"], np.log(kept["strike"] / 103.0))


def test_strike_at_forward_is_a_call() -> None:
    kept, _ = dl.select_otm(make_chain((NEAR,)), {NEAR: 100.0})
    assert kept.loc[kept["strike"] == 100.0, "option_type"].tolist() == ["call"]


def test_composite_smile_recovers_flat_vol() -> None:
    smile = dl.build_composite_smile(make_snapshot())
    np.testing.assert_allclose(smile.quotes["iv"], 0.2, rtol=1e-8)
    np.testing.assert_allclose(
        smile.quotes["total_variance"], 0.04 * smile.quotes["T"], rtol=1e-8
    )
    assert (smile.quotes["iv_spread"] > 0).all()
    assert len(smile.quotes) == smile.stages[-1].after


def test_delta_trim_removes_only_the_wings() -> None:
    full = dl.build_composite_smile(make_snapshot(), min_abs_delta=0.0)
    trimmed = dl.build_composite_smile(make_snapshot(), min_abs_delta=0.05)
    assert trimmed.stages[-1].dropped == len(full.quotes) - len(trimmed.quotes) > 0
    assert (trimmed.quotes["forward_delta"].abs() >= 0.05).all()
    # |delta| = N(phi d1) on the forward, checked directly.
    q = full.quotes
    phi = np.where(q["option_type"] == "call", 1.0, -1.0)
    s = 0.2 * np.sqrt(q["T"])
    np.testing.assert_allclose(
        q["forward_delta"], phi * ndtr(phi * (-q["k"] / s + s / 2)), atol=1e-8
    )


def test_cache_round_trip_and_offline_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads = []

    def fake_fetch(ticker: str) -> dl.OptionSnapshot:
        downloads.append(ticker)
        return make_snapshot()

    monkeypatch.setattr(dl, "fetch_option_chain", fake_fetch)
    first = dl.load_option_chain("TEST", raw_dir=tmp_path)
    second = dl.load_option_chain("TEST", raw_dir=tmp_path)
    assert downloads == ["TEST"]
    assert (second.asof, second.spot, second.rate) == (first.asof, SPOT, RATE)
    pd.testing.assert_frame_equal(second.chain, first.chain, check_dtype=False)
    dl.load_option_chain("TEST", raw_dir=tmp_path, refresh=True)
    assert downloads == ["TEST", "TEST"]


def test_incomplete_snapshot_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "TEST_20260101T000000Z.parquet").write_bytes(b"partial")
    monkeypatch.setattr(dl, "fetch_option_chain", lambda ticker: make_snapshot())
    assert dl.load_option_chain("TEST", raw_dir=tmp_path).spot == SPOT


def test_year_fraction_runs_to_the_new_york_close() -> None:
    asof = pd.Timestamp("2026-07-01T20:00:00Z")  # 16:00 EDT
    assert dl.year_fraction(pd.Timestamp("2026-07-02"), asof) == pytest.approx(1 / 365)
    assert dl.year_fraction(pd.Timestamp("2026-06-30"), asof) == 0.0


def test_bill_rate_conversion() -> None:
    rate = dl.bill_discount_to_continuous(0.04285)
    assert np.exp(-rate * 91 / 365) == pytest.approx(1 - 0.04285 * 91 / 360)
