"""Parity-implied forward price F(T) per expiry.

Put-call parity for European options, C - P = e^{-rT} (F - K), gives one estimate
per strike:

    F = K + e^{rT} (C - P)

Dividends and borrow costs are already inside C - P, so no dividend forecast is
needed. SPY options are American, which makes parity approximate. The early
exercise premium is smallest near the money, so only near-ATM strikes are used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ForwardEstimationError(ValueError):
    """Too few usable call/put pairs to imply a forward."""


@dataclass(frozen=True)
class ForwardEstimate:
    """Forward for one expiry, with the evidence behind it."""

    expiry: pd.Timestamp
    T: float
    forward: float
    dispersion: float  # max - min of the per-strike estimates, in price units
    strikes: tuple[float, ...]

    def implied_yield(self, spot: float, r: float) -> float:
        """Net carry yield q solving F = S e^{(r - q) T}."""
        return float(r - np.log(self.forward / spot) / self.T)


def estimate_forward(
    quotes: pd.DataFrame,
    r: float,
    *,
    n_candidates: int = 12,
    n_strikes: int = 6,
    min_strikes: int = 2,
) -> ForwardEstimate:
    """Estimate F(T) for one expiry from liquid near-ATM call/put pairs.

    The ATM strike is the one where |C - P| is smallest, so spot is not needed.
    Of the `n_candidates` strikes closest to it, the `n_strikes` with the tightest
    combined bid-ask spread are averaged with equal weight.

    Parameters
    ----------
    quotes
        Liquidity-filtered rows for a single expiry, holding both calls and puts,
        with columns expiry, T, strike, option_type, bid, ask and mid.
    """
    if quotes["expiry"].nunique() != 1:
        raise ValueError("estimate_forward needs quotes for exactly one expiry")
    expiry, T = quotes["expiry"].iloc[0], float(quotes["T"].iloc[0])

    table = quotes.assign(spread=quotes["ask"] - quotes["bid"]).pivot(
        index="strike", columns="option_type", values=["mid", "spread"]
    )
    if not {"call", "put"} <= set(table.columns.get_level_values(1)):
        raise ForwardEstimationError(f"{expiry:%Y-%m-%d}: calls or puts are missing")
    table = table.dropna()
    if len(table) < min_strikes:
        raise ForwardEstimationError(
            f"{expiry:%Y-%m-%d}: {len(table)} call/put pairs, need {min_strikes}"
        )

    strikes = table.index.to_numpy(dtype=float)
    parity = (table["mid"]["call"] - table["mid"]["put"]).to_numpy(dtype=float)
    spread = (table["spread"]["call"] + table["spread"]["put"]).to_numpy(dtype=float)

    atm = strikes[np.argmin(np.abs(parity))]
    near = np.argsort(np.abs(strikes - atm), kind="stable")[:n_candidates]
    chosen = np.sort(near[np.argsort(spread[near], kind="stable")[:n_strikes]])
    implied = strikes[chosen] + np.exp(r * T) * parity[chosen]
    return ForwardEstimate(
        expiry=expiry,
        T=T,
        forward=float(implied.mean()),
        dispersion=float(np.ptp(implied)),
        strikes=tuple(float(x) for x in strikes[chosen]),
    )


def estimate_forwards(
    quotes: pd.DataFrame, r: float
) -> dict[pd.Timestamp, ForwardEstimate]:
    """Estimate F(T) per expiry. Expiries without enough pairs are logged and skipped."""
    forwards: dict[pd.Timestamp, ForwardEstimate] = {}
    for expiry, group in quotes.groupby("expiry", sort=True):
        try:
            forwards[expiry] = estimate_forward(group, r)
        except ForwardEstimationError as error:
            logger.warning("No forward for %s", error)
    return forwards
