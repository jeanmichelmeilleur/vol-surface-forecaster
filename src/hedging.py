"""Delta-hedged short straddles: the variance risk premium as a trading P&L.

Ito result (decision 29)
------------------------
Sell an option priced and delta-hedged at implied volatility sigma_i. Over one
hedging interval, Ito's lemma and the Black-Scholes PDE give the hedged P&L

    dPnL = 1/2 Gamma_t S_t^2 (sigma_i^2 dt - (dS_t / S_t)^2) + O(dS^3)

with Gamma evaluated at sigma_i, so the total is a Gamma-weighted sum of implied
minus realized variance. The seller earns the premium when realized variance comes in
below implied, and the weighting by Gamma S^2 makes the result path-dependent: moves
near the strike late in the option's life count most.

Mechanics (decision 30)
-----------------------
Each trade sells one straddle with `tenor` trading days to expiry, struck at the
forward F = S e^{rT}, priced by Black-Scholes at the VIX with the 13-week T-bill rate
and zero dividends. The short is delta-hedged at every close with shares, the cash
balance earns r, and the straddle settles at intrinsic value. Time runs in trading
days (dt = 1/252). P&L is per $1 of spot at entry, without costs. The VIX prices a
30-day variance swap, which exceeds at-the-money volatility because of the skew, so
pricing at the VIX overstates the premium an at-the-money seller collects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.black_scholes import bs_greeks, bs_price

FloatArray = NDArray[np.float64]
DT = 1 / 252


def straddle_value(S: FloatArray, K: float, T: FloatArray, r: float, sigma: float) -> FloatArray:
    """Black-Scholes call plus put; intrinsic value at T = 0."""
    F = S * np.exp(r * T)
    return bs_price(F, K, T, r, sigma, True) + bs_price(F, K, T, r, sigma, False)


def hedged_short_straddle(
    path: FloatArray, sigma: float, r: float, dt: float = DT
) -> dict[str, float]:
    """One short straddle over `path` (spot at entry, each hedge date and expiry).

    Returns the hedged P&L and the Ito approximation, both per $1 of entry spot, the
    premium, and implied and realized volatility over the trade.
    """
    S = np.asarray(path, dtype=float)
    n = len(S) - 1
    T = (n - np.arange(n + 1)) * dt
    K = float(S[0] * np.exp(r * T[0]))
    value = straddle_value(S, K, T, r, sigma)
    live = slice(0, n)
    call = bs_greeks(S[live], K, T[live], r, sigma, True)
    put = bs_greeks(S[live], K, T[live], r, sigma, False)
    delta, gamma = call.delta + put.delta, 2 * call.gamma

    cash = value[0] - delta[0] * S[0]  # premium received, shares bought
    for j in range(n):
        cash = cash * np.exp(r * dt)
        if j + 1 < n:  # rebalance to the new delta at the next close
            cash -= (delta[j + 1] - delta[j]) * S[j + 1]
    shares = delta[n - 1]
    pnl = cash + shares * S[n] - value[n]

    returns = np.diff(S) / S[:-1]
    ito = 0.5 * gamma * S[:-1] ** 2 * (sigma**2 * dt - returns**2)
    log_returns = np.diff(np.log(S))
    return {
        "pnl": pnl / S[0],
        "ito": float(ito.sum()) / S[0],
        "premium": float(value[0]) / S[0],
        "implied_vol": sigma,
        "realized_vol": float(np.sqrt(np.sum(log_returns**2) / (n * dt))),
    }


def straddle_history(
    spot: pd.Series, implied_vol: pd.Series, rate: pd.Series, tenor: int = 21
) -> pd.DataFrame:
    """Non-overlapping short straddles, one entered every `tenor` trading days.

    `implied_vol` is annualized (VIX / 100) and `rate` continuously compounded, both
    known at each close. Indexed by entry date.
    """
    data = pd.concat({"S": spot, "vol": implied_vol, "r": rate}, axis=1).dropna()
    rows = {}
    for start in range(0, len(data) - tenor, tenor):
        window = data.iloc[start : start + tenor + 1]
        entry = window.iloc[0]
        rows[window.index[0]] = hedged_short_straddle(
            window["S"].to_numpy(), float(entry["vol"]), float(entry["r"])
        )
    return pd.DataFrame(rows).T.rename_axis("entry")
