"""Reproduce every version 2 result (decisions 15-35 in docs/decisions.md).

    python scripts/run_v2.py            # uses cached walk-forwards where present
    python scripts/run_v2.py --refresh  # recomputes them (about an hour)

Walk-forward forecasts are cached in data/processed/ (not in git). Every table is
printed; the figures come from scripts/make_figures.py.
"""

from __future__ import annotations

import argparse
import collections
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data_loader as dl  # noqa: E402
from src import garch, hedging, svi, vol_target, vrp  # noqa: E402
from src import vol_forecast as vf  # noqa: E402

TICKERS = ["SPY", "QQQ", "IWM", "XLF", "XLK"]
OUT = ROOT / "data" / "processed"


def walk_forward(prices: pd.DataFrame, horizon: int, cap: bool, refresh: bool) -> pd.DataFrame:
    """All seven models at one horizon; uncapped is primary (decision 16)."""
    path = OUT / f"wf_v2_h{horizon}_{'capped' if cap else 'uncapped'}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    fitters = {**vf.FITTERS, **garch.garch_fitters(prices)}
    forecasts = vf.walk_forward_forecasts(
        vf.build_panel(prices, horizon), horizon, fitters=fitters, limit_range=cap
    )
    if not np.isfinite(forecasts.drop(columns="realized")).all().all():
        raise RuntimeError(f"non-finite forecasts at h={horizon}")
    for name in garch.GARCH_SPECS:
        statuses = collections.Counter(s for *_, s in fitters[name].log)
        print(f"  h={horizon} {name}: {dict(statuses)}")
    OUT.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(path)
    return forecasts


def hgb_sensitivity(prices: pd.DataFrame, horizon: int, refresh: bool) -> pd.DataFrame:
    """Decision 17: tuned gradient boosting beside the fixed settings."""
    path = OUT / f"wf_v2_h{horizon}_hgb_sensitivity.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    fitters = {"HGB (pooled)": vf.fit_hgb, "HGB (tuned, sensitivity)": vf.fit_hgb_tuned}
    forecasts = vf.walk_forward_forecasts(
        vf.build_panel(prices, horizon), horizon, fitters=fitters, limit_range=False
    )
    forecasts.to_parquet(path)
    return forecasts


def show(title: str, table: pd.DataFrame | pd.Series) -> None:
    print(f"\n=== {title}")
    print(table.round(4).to_string())


def rate_history(index: pd.DatetimeIndex) -> pd.Series:
    """13-week T-bill, continuously compounded, carried forward over holidays."""
    irx = dl.load_price_history(["^IRX"])["Close"]["^IRX"] / 100
    rate = irx.map(lambda d: dl.bill_discount_to_continuous(max(d, 0.0)))
    return rate.reindex(index).ffill()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="recompute walk-forwards")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING)
    pd.set_option("display.width", 220)

    prices = dl.load_price_history(TICKERS)
    spy = prices["Close"]["SPY"]
    vix_all = dl.load_price_history(["^VIX"])["Close"]["^VIX"]
    vix = vix_all.reindex(spy.index)
    rate = rate_history(spy.index)

    # Phases A and B: forecasts at 1 and 5 days, uncapped and capped
    forecasts = {}
    for horizon in (1, 5, 21):
        for cap in (False, True):
            frame = walk_forward(prices, horizon, cap, args.refresh)
            forecasts[horizon, cap] = frame
            show(f"Losses, h={horizon}, {'capped' if cap else 'uncapped'}", vf.loss_table(frame))
            if not cap and horizon < 21:
                show(f"Diebold-Mariano, h={horizon}", vf.dm_table(frame, horizon))
    for horizon in (1, 5):
        frame = hgb_sensitivity(prices, horizon, args.refresh)
        show(f"Gradient boosting sensitivity, h={horizon}", vf.loss_table(frame))
    show("Volatility diagnostics (descriptive)",
         garch.volatility_diagnostics(garch.close_returns(prices)))

    # Phase C, Step 6: model-free implied variance from the SVI surface
    snapshot = dl.load_option_chain("SPY")
    fits = svi.fit_svi_surface(dl.build_composite_smile(snapshot).quotes)
    swap = {T: vrp.variance_swap_from_density(f.params, T) for T, f in fits.items()}
    atm = {T: float(f.params.total_variance(0.0)) / T for T, f in fits.items()}
    model_free, near, nxt = vrp.interpolate_variance(swap)
    day = snapshot.asof.tz_convert("America/New_York").normalize().tz_localize(None)
    print(f"\n=== Step 6, {day:%d %b %Y}: 30-day model-free vol {100 * np.sqrt(model_free):.2f}% "
          f"(expiries {365 * near:.1f} and {365 * nxt:.1f} days), "
          f"ATM {100 * np.sqrt(vrp.interpolate_variance(atm)[0]):.2f}%, "
          f"VIX close {vix_all.loc[day]:.2f}")

    # Phase C, Step 7: ex-post and ex-ante variance risk premium on SPY
    spy_forecasts = forecasts[21, False].xs("SPY", level="ticker").drop(columns="realized")
    premium = vrp.variance_risk_premium(vix, spy, spy_forecasts)
    premium.to_parquet(OUT / "vrp.parquet")
    rows = {}
    ex_post = premium.dropna(subset=["realized"])
    rows["ex post, full sample"] = vrp.newey_west_mean(ex_post["vrp_ex_post"], 21)
    both = ex_post.dropna(subset=["vrp_ex_ante_HAR-RV"])
    rows["ex post, ex-ante sample"] = vrp.newey_west_mean(both["vrp_ex_post"], 21)
    for model in spy_forecasts.columns:
        rows[f"ex ante, {model}"] = vrp.newey_west_mean(both[f"vrp_ex_ante_{model}"], 21)
    show("Variance risk premium (annualized variance, Newey-West 21 lags)", pd.DataFrame(rows).T)

    # Phase C, Step 5: delta-hedged short straddles and the Ito term
    trades = hedging.straddle_history(spy, vix / 100, rate).astype(float)
    trades.to_parquet(OUT / "straddles.parquet")
    slope, intercept = np.polyfit(trades["ito"], trades["pnl"], 1)
    show("Straddles", trades[["pnl", "ito", "premium"]].describe())
    print(f"corr(P&L, Ito) {trades['pnl'].corr(trades['ito']):.3f}, slope {slope:.3f}, "
          f"intercept {intercept:.4f}, hit rate {(trades['pnl'] > 0).mean():.0%}")

    # Phase D: volatility targeting on SPY with 5-day forecasts
    five_day = forecasts[5, False].xs("SPY", level="ticker").drop(columns="realized").dropna()
    weekly = vol_target.weekly_returns(spy, rate, five_day.index[:: vol_target.STEP])
    benchmark = weekly["spy"] - weekly["rf"]
    results, strategies = {}, {}
    hold = vol_target.strategy_excess(pd.Series(1.0, index=weekly.index), weekly)
    results["Buy and hold"] = vol_target.evaluate(hold, benchmark, weekly["rf"])
    for model in five_day.columns:
        strategies[model] = vol_target.strategy_excess(
            vol_target.target_weights(five_day[model]), weekly
        )
        results[model] = vol_target.evaluate(strategies[model], benchmark, weekly["rf"])
    weekly.to_parquet(OUT / "weekly_returns.parquet")
    pd.concat(strategies, axis=1).to_parquet(OUT / "vol_target.parquet")
    show("Volatility targeting (weekly, after costs)", pd.DataFrame(results).T)


if __name__ == "__main__":
    main()
