"""Realized variance, walk-forward timing (no lookahead), losses and the DM test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.data_loader as dl
import src.vol_forecast as vf

TICKERS = ["AAA", "BBB", "CCC"]
SETTINGS = {"window": 250, "step": 21}


def make_prices(n: int = 420, seed: int = 0) -> pd.DataFrame:
    """OHLC bars from intraday random walks whose vol follows a persistent AR(1)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    common = np.zeros(n)
    for i in range(1, n):
        common[i] = 0.97 * common[i - 1] + 0.12 * rng.normal()
    fields = {}
    for j, ticker in enumerate(TICKERS):
        vol = 0.01 * (1 + 0.2 * j) * np.exp(common + 0.1 * rng.normal(size=n))
        steps = vol[:, None] / np.sqrt(50) * rng.normal(size=(n, 50))
        gaps = 0.3 * vol * rng.normal(size=n)
        close = np.cumsum(gaps + steps.sum(axis=1)) + np.log(100)
        open_ = close - steps.sum(axis=1)
        path = np.column_stack([open_, open_[:, None] + np.cumsum(steps, axis=1)])
        for name, values in (
            ("Open", open_), ("High", path.max(axis=1)),
            ("Low", path.min(axis=1)), ("Close", close),
        ):
            fields[(name, ticker)] = np.exp(values)
    return pd.DataFrame(fields, index=dates).sort_index(axis=1)


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    return make_prices()


def test_realized_variance_matches_formula_and_is_positive(prices: pd.DataFrame) -> None:
    rv = vf.realized_variance(prices)
    bar = {f: np.log(prices[(f, "AAA")]) for f in ("Open", "High", "Low", "Close")}
    i = 7
    expected = (
        (bar["Open"].iloc[i] - bar["Close"].iloc[i - 1]) ** 2
        + 0.5 * (bar["High"].iloc[i] - bar["Low"].iloc[i]) ** 2
        - (2 * np.log(2) - 1) * (bar["Close"].iloc[i] - bar["Open"].iloc[i]) ** 2
    )
    assert rv["AAA"].iloc[i - 1] == pytest.approx(expected)
    assert len(rv) == len(prices) - 1
    assert (rv > 0).all().all()


def test_realized_variance_is_roughly_unbiased() -> None:
    """On a constant-vol random walk the proxy averages to the true variance."""
    rng = np.random.default_rng(3)
    steps = 0.01 / np.sqrt(1000) * rng.normal(size=(4000, 1000))
    path = np.cumsum(steps, axis=1)
    close = np.cumsum(path[:, -1])
    open_ = close - path[:, -1]
    bars = {
        "Open": open_,
        "High": open_ + np.maximum(path.max(axis=1), 0),
        "Low": open_ + np.minimum(path.min(axis=1), 0),
        "Close": close,
    }
    frame = pd.DataFrame({(k, "X"): np.exp(v) for k, v in bars.items()})
    assert vf.realized_variance(frame)["X"].mean() == pytest.approx(1e-4, rel=0.06)


@pytest.mark.parametrize("horizon", [1, 5])
def test_features_and_target_timing(prices: pd.DataFrame, horizon: int) -> None:
    rv = vf.realized_variance(prices)["AAA"]
    panel = vf.build_panel(prices, horizon).xs("AAA", level="ticker")
    i = 100
    row = panel.loc[rv.index[i]]
    assert row["log_rv_d"] == pytest.approx(np.log(rv.iloc[i]))
    assert row["log_rv_w"] == pytest.approx(np.log(rv.iloc[i - 4 : i + 1].mean()))
    assert row["log_rv_m"] == pytest.approx(np.log(rv.iloc[i - 21 : i + 1].mean()))
    assert row["target"] == pytest.approx(rv.iloc[i + 1 : i + 1 + horizon].mean())
    assert panel["target"].isna().sum() == horizon
    assert panel["target"].iloc[-horizon:].isna().all()


@pytest.mark.parametrize("horizon", [1, 5, 22])
def test_folds_never_train_on_unseen_targets(horizon: int) -> None:
    folds = vf.walk_forward_folds(1000, horizon, window=300, step=21)
    assert folds[0].train_start == 0
    for fold in folds:
        assert fold.train_end + horizon == fold.test_start  # known, with no slack
        assert fold.train_end - fold.train_start + 1 == 300  # rolling, not expanding
    tested = [i for f in folds for i in range(f.test_start, f.test_end + 1)]
    assert tested == list(range(folds[0].test_start, 1000))  # each date tested once


@pytest.mark.parametrize("horizon", [1, 5])
def test_no_lookahead(prices: pd.DataFrame, horizon: int) -> None:
    """Rewriting all prices after a cutoff must not change any forecast up to it."""
    cutoff = 350
    altered = prices.copy()
    shock = np.random.default_rng(9).uniform(0.5, 2.0, size=len(prices) - cutoff - 1)
    altered.iloc[cutoff + 1 :] = altered.iloc[cutoff + 1 :].mul(shock, axis=0)
    last = prices.index[cutoff]

    def forecasts(data: pd.DataFrame) -> pd.DataFrame:
        return vf.walk_forward_forecasts(vf.build_panel(data, horizon), horizon, **SETTINGS)

    before, after = forecasts(prices), forecasts(altered)
    past = before.index.get_level_values("date") <= last
    assert past.sum() > 100
    pd.testing.assert_frame_equal(before.loc[past, vf.MODELS], after.loc[past, vf.MODELS])
    # The shock does reach later forecasts, so the comparison above has teeth.
    assert not np.allclose(before.loc[~past, vf.MODELS], after.loc[~past, vf.MODELS])


def test_fitters_only_receive_purged_rows(prices: pd.DataFrame) -> None:
    horizon, seen = 5, []
    panel = vf.build_panel(prices, horizon)
    dates = panel.index.get_level_values("date").unique()

    def spy(train: pd.DataFrame, h: int) -> vf.Predictor:
        def predict(rows: pd.DataFrame) -> np.ndarray:
            assert "target" not in rows.columns
            first_test = dates.get_loc(rows.index.get_level_values("date").min())
            last_train = dates.get_loc(train.index.get_level_values("date").max())
            seen.append(first_test - last_train)
            assert train["target"].notna().all()
            return np.ones(len(rows))

        return predict

    vf.walk_forward_forecasts(panel, horizon, fitters={"spy": spy}, **SETTINGS)
    assert seen and set(seen) == {horizon}


def test_forecasts_stay_inside_each_assets_training_range() -> None:
    def frame(values: list[float], dates: list[str]) -> pd.DataFrame:
        index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "ticker"])
        return pd.DataFrame({"target": values}, index=index)

    train = frame([1.0, 10.0, 2.0, 20.0], ["d1", "d2"])
    test = frame([np.nan] * 4, ["d3", "d4"])
    limited = vf.limit_to_training_range(np.array([50.0, 50.0, 1.5, 0.1]), test, train)
    assert limited.tolist() == [2.0, 20.0, 1.5, 10.0]


def test_forecasts_are_positive_and_complete(prices: pd.DataFrame) -> None:
    forecasts = vf.walk_forward_forecasts(vf.build_panel(prices), **SETTINGS)
    assert list(forecasts.columns) == ["realized", *vf.MODELS]
    assert (forecasts[vf.MODELS] > 0).all().all()
    assert not forecasts.index.duplicated().any()
    # The latest forecast exists although its outcome is still unknown.
    assert forecasts["realized"].isna().sum() == len(TICKERS)


def test_har_recovers_known_coefficients() -> None:
    rng = np.random.default_rng(4)
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=3000), ["AAA"]], names=["date", "ticker"]
    )
    rows = pd.DataFrame(rng.normal(size=(3000, 3)), index=index, columns=vf.HAR_FEATURES)
    noise = 0.5 * rng.normal(size=3000)
    rows["target"] = np.exp(-9 + rows.to_numpy() @ [0.3, 0.4, 0.2] + noise)
    zero = pd.DataFrame(0.0, index=index[:1], columns=vf.HAR_FEATURES)
    # Smearing must supply the lognormal mean factor exp(0.5^2 / 2).
    assert vf.fit_har(rows, 1)(zero)[0] == pytest.approx(np.exp(-9 + 0.125), rel=0.04)


def test_qlike_properties() -> None:
    assert vf.qlike(2.0, 2.0) == pytest.approx(0.0)
    assert vf.qlike(1.0, 0.5) == pytest.approx(2 - np.log(2) - 1)
    assert vf.qlike(1.0, 0.5) > vf.qlike(1.0, 2.0) > 0  # under-prediction costs more
    rv = np.random.default_rng(0).gamma(2.0, 0.5, 200_000)
    grid = np.linspace(0.5, 1.5, 101)
    best = grid[np.argmin([vf.qlike(rv, f).mean() for f in grid])]
    assert best == pytest.approx(rv.mean(), abs=0.011)  # minimized by the mean


def test_loss_table_values() -> None:
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=2), ["AAA"]], names=["date", "ticker"]
    )
    variance = (np.array([0.10, 0.20]) ** 2) / 252
    frame = pd.DataFrame({"realized": variance, "EWMA": variance[::-1]}, index=index)
    frame["Perfect"] = variance
    table = vf.loss_table(frame)
    assert table.loc["EWMA", "RMSE (vol pts)"] == pytest.approx(10.0)
    assert table.loc["Perfect", "QLIKE"] == pytest.approx(0.0)
    assert table.loc["Perfect", "QLIKE vs EWMA"] == pytest.approx(-1.0)


def test_dm_detects_difference_and_is_antisymmetric() -> None:
    rng = np.random.default_rng(1)
    base = rng.gamma(2.0, 1.0, 1000)
    worse = base + 0.2 + rng.normal(0, 1, 1000)
    forward, backward = vf.diebold_mariano(base, worse), vf.diebold_mariano(worse, base)
    assert forward.statistic < -3 and forward.p_value < 0.01
    assert backward.statistic == pytest.approx(-forward.statistic)
    assert vf.diebold_mariano(base, base).p_value == 1.0


def test_dm_size_under_autocorrelated_null() -> None:
    """With equal expected losses, a 5% test should reject about 5% of the time."""
    rng = np.random.default_rng(2)
    rejections = 0
    for _ in range(500):
        noise = rng.normal(size=1004)
        overlapping = np.convolve(noise, np.ones(5), "valid")  # like a 5-day target
        rejections += vf.diebold_mariano(overlapping, np.zeros(1000), 5).p_value < 0.05
    assert 0.02 < rejections / 500 < 0.11


def test_dm_table_averages_assets_and_adjusts_p_values(prices: pd.DataFrame) -> None:
    forecasts = vf.walk_forward_forecasts(vf.build_panel(prices), **SETTINGS)
    table = vf.dm_table(forecasts)
    assert len(table) == 6
    assert (table["p_holm"] >= table["p_value"]).all()
    assert (table["p_holm"] <= 1).all()
    # Duplicating every asset adds no information, so nothing may change.
    twin = forecasts.rename(index=lambda t: f"{t}2", level="ticker")
    doubled = vf.dm_table(pd.concat([forecasts, twin]).sort_index())
    np.testing.assert_allclose(doubled["dm_stat"], table["dm_stat"])


def test_incomplete_session_is_dropped() -> None:
    dates = pd.DatetimeIndex(["2026-12-16", "2026-12-17"])
    frame = pd.DataFrame({"Close": [1.0, 2.0]}, index=dates)
    midday = pd.Timestamp("2026-12-17T18:43:00Z")
    evening = pd.Timestamp("2026-12-17T21:30:00Z")
    assert len(dl.drop_incomplete_session(frame, midday)) == 1
    assert len(dl.drop_incomplete_session(frame, evening)) == 2


def test_price_cache_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prices: pd.DataFrame
) -> None:
    calls = []

    def fake(tickers: list[str], start: str) -> pd.DataFrame:
        calls.append(tickers)
        return prices

    monkeypatch.setattr(dl, "fetch_price_history", fake)
    first = dl.load_price_history(TICKERS, raw_dir=tmp_path)
    second = dl.load_price_history(TICKERS[::-1], raw_dir=tmp_path)  # order ignored
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second, check_freq=False)
    dl.load_price_history(TICKERS, raw_dir=tmp_path, refresh=True)
    assert len(calls) == 2


def test_hgb_grid_is_the_frozen_one() -> None:
    assert len(vf.HGB_GRID) == 8
    assert vf.HGB_FIXED in vf.HGB_GRID
    assert {g["learning_rate"] for g in vf.HGB_GRID} == {0.05, 0.1}
    assert {g["max_leaf_nodes"] for g in vf.HGB_GRID} == {8, 31}
    assert {g["min_samples_leaf"] for g in vf.HGB_GRID} == {100, 20}


def test_time_split_is_ordered_and_purged(prices: pd.DataFrame) -> None:
    panel = vf.build_panel(prices, horizon=5)
    inner, holdout = vf._time_split(panel, 5)
    inner_dates = inner.index.get_level_values("date").unique()
    holdout_dates = holdout.index.get_level_values("date").unique()
    all_dates = panel.index.get_level_values("date").unique().sort_values()
    gap = all_dates.get_loc(holdout_dates.min()) - all_dates.get_loc(inner_dates.max())
    assert gap > 5  # the last fitting target ends before validation starts
    assert len(holdout_dates) == pytest.approx(0.2 * len(all_dates), abs=2)


def test_tuned_hgb_picks_from_grid_and_ignores_test_rows(prices: pd.DataFrame) -> None:
    panel = vf.build_panel(prices, horizon=1)
    train, test = panel.iloc[: 3 * 300], panel.iloc[3 * 300 :]
    predict = vf.fit_hgb_tuned(train, 1)
    assert predict.settings in vf.HGB_GRID
    before = predict(test)
    shuffled = panel.copy()
    shuffled.loc[test.index, "target"] = 1.0  # the future cannot influence the fit
    again = vf.fit_hgb_tuned(shuffled.iloc[: 3 * 300], 1)(test)
    np.testing.assert_allclose(before, again)
    assert (before > 0).all()
