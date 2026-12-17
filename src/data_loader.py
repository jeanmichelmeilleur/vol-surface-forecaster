"""Option chain download, local cache, quote filters and the composite OTM smile.

Pipeline order:

    load_option_chain -> apply_liquidity_filters -> estimate_forwards -> select_otm

The forward sits between the two filters because parity needs calls and puts at the
same strike, while the OTM filter keeps only one of them.
"""

from __future__ import annotations

import json
import logging
import ssl
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.black_scholes import bs_greeks, implied_vol
from src.forward import ForwardEstimate, estimate_forwards

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
MARKET_TZ = "America/New_York"
SECONDS_PER_YEAR = 365.0 * 24 * 3600


@dataclass(frozen=True)
class OptionSnapshot:
    """One download of a full option chain.

    `chain` has one row per contract: expiry, T, option_type ('call' or 'put'),
    strike, bid, ask, mid, last_price, volume, open_interest and last_trade.
    """

    ticker: str
    asof: pd.Timestamp  # UTC
    spot: float
    rate: float  # continuously compounded
    chain: pd.DataFrame


@dataclass(frozen=True)
class FilterStage:
    """Contracts entering and leaving one filter."""

    name: str
    before: int
    dropped: int

    @property
    def after(self) -> int:
        return self.before - self.dropped


# --------------------------------------------------------------------------- cache


def load_option_chain(
    ticker: str = "SPY", *, refresh: bool = False, raw_dir: Path = RAW_DIR
) -> OptionSnapshot:
    """Return the latest cached snapshot, downloading only if none exists.

    With `refresh=True` a new snapshot is always downloaded. Older snapshots are kept.
    """
    if not refresh:
        # The .json file is written last, so its presence marks a complete snapshot.
        cached = sorted(raw_dir.glob(f"{ticker}_*.json"))
        if cached:
            logger.info("Using cached chain %s", cached[-1].stem)
            return read_snapshot(cached[-1])
    snapshot = fetch_option_chain(ticker)
    write_snapshot(snapshot, raw_dir)
    return snapshot


def write_snapshot(snapshot: OptionSnapshot, raw_dir: Path = RAW_DIR) -> Path:
    """Save the chain as Parquet and its metadata as JSON. Returns the JSON path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{snapshot.ticker}_{snapshot.asof:%Y%m%dT%H%M%SZ}"
    snapshot.chain.to_parquet(raw_dir / f"{stem}.parquet", index=False)
    meta = {
        "ticker": snapshot.ticker,
        "asof": snapshot.asof.isoformat(),
        "spot": snapshot.spot,
        "rate": snapshot.rate,
    }
    path = raw_dir / f"{stem}.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def read_snapshot(path: Path) -> OptionSnapshot:
    """Read a snapshot from its JSON path."""
    meta = json.loads(path.read_text(encoding="utf-8"))
    return OptionSnapshot(
        ticker=meta["ticker"],
        asof=pd.Timestamp(meta["asof"]),
        spot=float(meta["spot"]),
        rate=float(meta["rate"]),
        chain=pd.read_parquet(path.with_suffix(".parquet")),
    )


# ------------------------------------------------------------------------ download


@contextmanager
def market_session() -> Iterator[Any]:
    """HTTP session for yfinance that trusts certifi and the OS certificate store."""
    from curl_cffi import requests

    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "ca.pem"
        bundle.write_text(_ca_bundle(), encoding="utf-8")
        with requests.Session(impersonate="chrome", verify=str(bundle)) as session:
            yield session


def fetch_option_chain(ticker: str = "SPY") -> OptionSnapshot:
    """Download every listed expiry, the spot price and the 13-week T-bill rate."""
    import yfinance as yf

    with market_session() as session:
        handle = yf.Ticker(ticker, session=session)
        asof = pd.Timestamp(datetime.now(UTC))
        frames: list[pd.DataFrame] = []
        for expiry in handle.options:
            try:
                option_chain = handle.option_chain(expiry)
            except Exception as error:  # one bad expiry must not lose the rest
                logger.warning("Skipping expiry %s: %s", expiry, error)
                continue
            for side, quotes in (("call", option_chain.calls), ("put", option_chain.puts)):
                if not quotes.empty:
                    frames.append(_tidy_quotes(quotes, side, expiry, asof))
        if not frames:
            raise RuntimeError(f"No option quotes returned for {ticker}")
        spot = float(handle.fast_info["lastPrice"])
        bill = yf.Ticker("^IRX", session=session).history(period="5d")["Close"]
    bill = bill.dropna()
    if bill.empty:
        raise RuntimeError("No ^IRX quote returned, so the risk-free rate is unknown")
    rate = bill_discount_to_continuous(float(bill.iloc[-1]) / 100.0)
    chain = pd.concat(frames, ignore_index=True)
    logger.info(
        "Fetched %d %s contracts, %d expiries, spot %.2f, rate %.4f",
        len(chain), ticker, chain["expiry"].nunique(), spot, rate,
    )
    return OptionSnapshot(ticker=ticker, asof=asof, spot=spot, rate=rate, chain=chain)


def _ca_bundle() -> str:
    """certifi roots plus the roots the operating system trusts, as PEM text.

    Antivirus and corporate proxies that scan HTTPS re-sign traffic with a root that
    exists only in the OS store. Adding it keeps certificate verification on.
    """
    import certifi

    system = ssl.create_default_context().get_ca_certs(binary_form=True)
    return Path(certifi.where()).read_text(encoding="utf-8") + "".join(
        ssl.DER_cert_to_PEM_cert(cert) for cert in system
    )


def bill_discount_to_continuous(discount: float, days: int = 91) -> float:
    """Convert a T-bill bank-discount yield (ACT/360) to a continuous ACT/365 rate."""
    return float(-np.log(1.0 - discount * days / 360.0) * 365.0 / days)


def year_fraction(expiry: pd.Timestamp, asof: pd.Timestamp) -> float:
    """ACT/365 time from `asof` to 16:00 New York on the expiry date, floored at 0."""
    close = (expiry.normalize() + pd.Timedelta(hours=16)).tz_localize(MARKET_TZ)
    return max((close - asof).total_seconds() / SECONDS_PER_YEAR, 0.0)


def _tidy_quotes(
    quotes: pd.DataFrame, side: str, expiry: str, asof: pd.Timestamp
) -> pd.DataFrame:
    """Rename yfinance columns and add expiry, T, option_type and mid."""
    date = pd.Timestamp(expiry)
    return pd.DataFrame(
        {
            "expiry": date,
            "T": year_fraction(date, asof),
            "option_type": side,
            "strike": quotes["strike"].astype(float),
            "bid": quotes["bid"].astype(float),
            "ask": quotes["ask"].astype(float),
            "mid": 0.5 * (quotes["bid"] + quotes["ask"]).astype(float),
            "last_price": quotes["lastPrice"].astype(float),
            "volume": quotes["volume"].astype(float).fillna(0.0),
            "open_interest": quotes["openInterest"].astype(float).fillna(0.0),
            "last_trade": quotes["lastTradeDate"],
        }
    )


# -------------------------------------------------------------------- daily prices


def load_price_history(
    tickers: Sequence[str],
    start: str = "2005-01-01",
    *,
    refresh: bool = False,
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    """Adjusted daily OHLC with columns (field, ticker), cached as one Parquet file.

    The cache never expires by itself. Use `refresh=True` to extend the history.
    """
    names = sorted(tickers)
    path = raw_dir / f"prices_{'-'.join(names)}_{start}.parquet"
    if path.exists() and not refresh:
        logger.info("Using cached prices %s", path.name)
        return pd.read_parquet(path)
    prices = fetch_price_history(names, start)
    raw_dir.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(path)
    return prices


def fetch_price_history(tickers: list[str], start: str) -> pd.DataFrame:
    """Download split- and dividend-adjusted daily OHLC bars on common dates."""
    import yfinance as yf

    with market_session() as session:
        raw = yf.download(
            tickers, start=start, auto_adjust=True, session=session, progress=False
        )
    prices = raw[["Open", "High", "Low", "Close"]]
    missing = [t for t in tickers if prices["Close"].get(t, pd.Series()).dropna().empty]
    if missing:
        raise RuntimeError(f"No prices returned for {missing}")
    prices = drop_incomplete_session(prices, pd.Timestamp(datetime.now(UTC)))
    complete = prices.dropna()
    logger.info("Prices: %d days, %d dropped as incomplete", len(complete),
                len(prices) - len(complete))
    return complete


def drop_incomplete_session(prices: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Drop today's bar until 16:15 New York: its high, low and close are not final."""
    local = now.tz_convert(MARKET_TZ)
    finished = local >= local.normalize() + pd.Timedelta(hours=16, minutes=15)
    today = local.normalize().tz_localize(None)
    return prices[prices.index <= today] if finished else prices[prices.index < today]


# ------------------------------------------------------------------------- filters


def _apply_stages(
    chain: pd.DataFrame, rules: list[tuple[str, pd.Series]]
) -> tuple[pd.DataFrame, list[FilterStage]]:
    """Apply keep-masks in order. A contract counts against the first rule it fails."""
    alive = pd.Series(True, index=chain.index)
    stages = []
    for name, keep in rules:
        survivors = alive & keep
        before = int(alive.sum())
        stage = FilterStage(name, before, before - int(survivors.sum()))
        logger.info(
            "Filter %-22s dropped %5d of %5d", stage.name, stage.dropped, stage.before
        )
        stages.append(stage)
        alive = survivors
    return chain[alive].reset_index(drop=True), stages


def apply_liquidity_filters(
    chain: pd.DataFrame,
    *,
    max_relative_spread: float = 0.50,
    min_open_interest: float = 10,
) -> tuple[pd.DataFrame, list[FilterStage]]:
    """Drop bid <= 0, then (ask - bid) / mid > 0.50, then open interest < 10.

    Missing bids fail the first rule. Missing asks and crossed quotes (ask < bid)
    fail the spread rule.
    """
    relative_spread = (chain["ask"] - chain["bid"]) / chain["mid"]
    return _apply_stages(
        chain,
        [
            ("bid <= 0", chain["bid"] > 0),
            (
                f"spread/mid > {max_relative_spread:.2f}",
                relative_spread.between(0.0, max_relative_spread),
            ),
            (
                f"open interest < {min_open_interest:g}",
                chain["open_interest"] >= min_open_interest,
            ),
        ],
    )


def select_otm(
    chain: pd.DataFrame, forwards: Mapping[pd.Timestamp, float]
) -> tuple[pd.DataFrame, list[FilterStage]]:
    """Keep puts with K < F and calls with K >= F, adding columns `forward` and `k`.

    k = ln(K / F) is log-moneyness. Expiries missing from `forwards` are dropped as
    their own stage.
    """
    forward = chain["expiry"].map(dict(forwards)).astype(float)
    is_call = chain["option_type"] == "call"
    quotes = chain.assign(forward=forward, k=np.log(chain["strike"] / forward))
    return _apply_stages(
        quotes,
        [
            ("no forward for expiry", forward.notna()),
            ("in the money", is_call == (chain["strike"] >= forward)),
        ],
    )


@dataclass(frozen=True)
class CompositeSmile:
    """OTM quotes with implied vols, and how they were obtained."""

    quotes: pd.DataFrame
    forwards: dict[pd.Timestamp, ForwardEstimate]
    stages: list[FilterStage]


def build_composite_smile(
    snapshot: OptionSnapshot, *, min_days: float = 1.0, min_abs_delta: float = 0.05
) -> CompositeSmile:
    """Run every filter, imply forwards, and invert mids to implied vols.

    Adds `iv`, `total_variance` = iv^2 T, and `iv_spread`, the bid-ask width in vol
    units (price spread / vega). Contracts with less than `min_days` to expiry are
    dropped first: their smiles are dominated by intraday noise. Contracts whose
    forward delta is below `min_abs_delta` in size are dropped last: they carry little
    information but pull the five SVI parameters away from the money.
    """
    long_enough = snapshot.chain["T"] * 365.0 >= min_days
    chain, stages = _apply_stages(
        snapshot.chain, [(f"T < {min_days:g} days", long_enough)]
    )
    liquid, liquidity_stages = apply_liquidity_filters(chain)
    forwards = estimate_forwards(liquid, snapshot.rate)
    otm, otm_stages = select_otm(liquid, {e: f.forward for e, f in forwards.items()})

    is_call = (otm["option_type"] == "call").to_numpy()
    F, K, T = (otm[c].to_numpy(dtype=float) for c in ("forward", "strike", "T"))
    result = implied_vol(otm["mid"].to_numpy(), F, K, T, snapshot.rate, is_call)
    logger.info("IV solver outcomes: %s", result.counts())
    otm = otm.assign(iv=result.iv, total_variance=result.iv**2 * T)
    quotes, iv_stages = _apply_stages(
        otm, [("no implied vol", pd.Series(result.valid, index=otm.index))]
    )
    # With S = F e^{-rT} and q = 0 the Greeks see exactly this forward.
    T = quotes["T"].to_numpy(dtype=float)
    greeks = bs_greeks(
        quotes["forward"].to_numpy() * np.exp(-snapshot.rate * T),
        quotes["strike"].to_numpy(),
        T,
        snapshot.rate,
        quotes["iv"].to_numpy(),
        (quotes["option_type"] == "call").to_numpy(),
    )
    # With q = 0 delta carries no discount factor: |delta| is N(d1) for calls and
    # N(-d1) for puts, so the cutoff means the same thing at every expiry.
    quotes = quotes.assign(
        iv_spread=(quotes["ask"] - quotes["bid"]) / greeks.vega,
        forward_delta=greeks.delta,
    )
    quotes, delta_stages = _apply_stages(
        quotes,
        [(f"|delta| < {min_abs_delta:g}", quotes["forward_delta"].abs() >= min_abs_delta)],
    )
    return CompositeSmile(
        quotes=quotes.sort_values(["expiry", "strike"], ignore_index=True),
        forwards=forwards,
        stages=stages + liquidity_stages + otm_stages + iv_stages + delta_stages,
    )
