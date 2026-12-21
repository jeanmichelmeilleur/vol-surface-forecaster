"""Matplotlib figures for the volatility surface and the forecast study.

Every function returns a Figure and draws nothing to screen, so it can be shown in a
notebook or saved with `save_figure`. Colors are fixed by meaning: expiries use light
to dark blue from short to long, and each forecasting model keeps one hue everywhere.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
from numpy.typing import ArrayLike, NDArray

from src.black_scholes import implied_vol
from src.svi import SVIFit, g_function, risk_neutral_density
from src.vol_forecast import annualized_vol, observation_losses

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, QUOTE = "#257de0", "#9a9a9a"
EXPIRY_COLORS = ("#84b9f3", "#257de0", "#0f4a96")  # short to long
MODEL_COLORS = {
    "HAR-RV": "#257de0",
    "Ridge (pooled)": "#f47230",
    "HGB (pooled)": "#00b894",
}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)


def _style(ax: Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9.5)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9.5)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def _figure(width: float, height: float, title: str) -> Figure:
    figure = Figure(figsize=(width, height), facecolor="white", layout="constrained")
    figure.suptitle(title, x=0.01, ha="left", fontsize=14, weight="bold", color=INK)
    return figure


def save_figure(figure: Figure, path: Path, dpi: int = 200) -> Path:
    """Write the figure, creating the folder if needed. The suffix sets the format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def nearest_maturities(
    fits: Mapping[float, SVIFit], days: Sequence[float] = (30, 90, 365)
) -> list[float]:
    """The fitted T closest to each requested number of days, without repeats."""
    available = np.array(sorted(fits))
    chosen = {float(available[np.argmin(np.abs(available * 365 - d))]) for d in days}
    return sorted(chosen)


def bid_ask_vols(quotes: pd.DataFrame, rate: float) -> tuple[NDArray, NDArray]:
    """Implied vols at the bid and at the ask, NaN where a side has none."""
    is_call = (quotes["option_type"] == "call").to_numpy()
    args = [quotes[c].to_numpy(dtype=float) for c in ("forward", "strike", "T")]
    sides = [implied_vol(quotes[s].to_numpy(), *args, rate, is_call) for s in ("bid", "ask")]
    bid, ask = (np.where(side.valid, side.iv, np.nan) for side in sides)
    return bid, ask


def plot_smiles(
    quotes: pd.DataFrame,
    fits: Mapping[float, SVIFit],
    rate: float,
    maturities: Sequence[float] | None = None,
) -> Figure:
    """SVI fit against the bid-ask range of implied vol, one column per expiry.

    Spreads are far thinner than the smile is tall, so the lower row repeats them
    relative to the fit: a bar that crosses zero means the fit is inside the spread.
    """
    maturities = nearest_maturities(fits) if maturities is None else maturities
    figure = _figure(12, 6.2, "SVI smile fits against quoted bid-ask implied volatility")
    axes = figure.subplots(
        2, len(maturities), sharex="col", sharey="row", squeeze=False, height_ratios=[1.7, 1]
    )
    for (ax, residual), T in zip(axes.T, maturities):
        rows, fit = quotes[quotes["T"] == T], fits[T]
        bid, ask = bid_ask_vols(rows, rate)
        ax.vlines(rows["k"], bid, ask, color=QUOTE, linewidth=3.5, label="Bid-ask range")
        k = np.linspace(fit.k_min, fit.k_max, 400)
        ax.plot(k, fit.params.implied_vol(k, T), color=BLUE, linewidth=1.6, label="SVI fit")
        _style(ax, f"{rows['expiry'].iloc[0]:%d %b %Y}  ({T * 365:.0f} days)")
        ax.text(
            0.97, 0.95, f"RMSE {100 * fit.rmse_iv:.2f} vol pts\n{fit.n_points} strikes",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=MUTED,
        )
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(5))

        model = fit.params.implied_vol(rows["k"], T)
        residual.vlines(
            rows["k"], 100 * (bid - model), 100 * (ask - model), color=QUOTE, linewidth=2.2
        )
        residual.axhline(0, color=BLUE, linewidth=1.6)
        _style(residual, "", "Log-moneyness  k = ln(K / F)")
    axes[0, 0].set_ylabel("Implied volatility", color=MUTED, fontsize=9.5)
    axes[1, 0].set_ylabel("Bid-ask minus fit (vol pts)", color=MUTED, fontsize=9.5)
    axes[0, 0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="lower left")
    return figure


def plot_density(
    fits: Mapping[float, SVIFit], maturities: Sequence[float] | None = None
) -> Figure:
    """Gatheral's g(k), and the risk-neutral density it implies.

    The x-axis is k in units of ATM standard deviations, so expiries are comparable.
    Lines are faint where the curve extrapolates beyond the quotes.
    """
    maturities = nearest_maturities(fits) if maturities is None else maturities
    figure = _figure(12, 4.4, "No butterfly arbitrage: g(k) and the density stay non-negative")
    left, right = figure.subplots(1, 2)
    z = np.linspace(-5, 4, 1801)
    lowest = np.inf
    for T, color in zip(maturities, EXPIRY_COLORS):
        fit = fits[T]
        scale = float(np.sqrt(fit.params.total_variance(0.0)))
        k = z * scale
        g = g_function(fit.params, k)
        lowest = min(lowest, float(g.min()))
        density = scale * risk_neutral_density(fit.params, k)
        quoted = (k >= fit.k_min) & (k <= fit.k_max)
        for ax, y in ((left, g), (right, density)):
            ax.plot(z, y, color=color, linewidth=1.4, alpha=0.45)
            ax.plot(
                z[quoted], y[quoted], color=color, linewidth=2.2,
                label=f"{T * 365:.0f} days",
            )
    for ax in (left, right):
        ax.axhline(0, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    xlabel = "Log-moneyness in ATM standard deviations"
    _style(left, "Gatheral's g(k), arbitrage if below 0", xlabel, "g(k)")
    _style(right, "Implied risk-neutral density of log-moneyness", xlabel, "Density")
    left.text(
        0.02, 0.95, f"Lowest value shown: {lowest:.4f}", transform=left.transAxes,
        va="top", fontsize=9, color=MUTED,
    )
    left.set_ylim(min(-0.12, 1.1 * lowest), None)
    right.legend(
        frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left",
        title="Expiry (faint = beyond quotes)", title_fontsize=9,
    )
    right.get_legend().get_title().set_color(MUTED)
    return figure


def surface_grid(
    fits: Mapping[float, SVIFit], z: ArrayLike, maturities: ArrayLike
) -> NDArray[np.float64]:
    """Implied vol at ATM-standardized moneyness z (columns) and maturity (rows).

    Total variance is interpolated linearly in T at fixed k. Between slices free of
    calendar arbitrage this cannot create any.
    """
    nodes = np.array(sorted(fits))
    targets = np.asarray(maturities, dtype=float)
    if targets.min() < nodes[0] or targets.max() > nodes[-1]:
        raise ValueError("maturities must lie inside the fitted range")
    out = []
    for T in targets:
        i = int(np.clip(np.searchsorted(nodes, T), 1, len(nodes) - 1))
        near, far = fits[nodes[i - 1]].params, fits[nodes[i]].params
        share = (T - nodes[i - 1]) / (nodes[i] - nodes[i - 1])

        def variance(k: ArrayLike) -> NDArray[np.float64]:
            return (1 - share) * near.total_variance(k) + share * far.total_variance(k)

        out.append(np.sqrt(variance(np.asarray(z) * np.sqrt(variance(0.0))) / T))
    return np.array(out)


def plot_surface(fits: Mapping[float, SVIFit], min_days: float = 14) -> Figure:
    """Fitted implied volatility surface over moneyness and time to expiry."""
    z = np.linspace(-2.0, 1.25, 80)
    nodes = np.array(sorted(fits))
    maturities = np.geomspace(max(min_days / 365, nodes[0]), nodes[-1], 80)
    iv = 100 * surface_grid(fits, z, maturities)
    x, y = np.meshgrid(z, np.log(maturities))
    figure = _figure(9, 6.2, "Fitted SVI implied volatility surface")
    ax = figure.add_subplot(projection="3d")
    mesh = ax.plot_surface(
        x, y, iv, cmap=BLUES, rcount=80, ccount=80, linewidth=0, antialiased=True
    )
    ax.plot_wireframe(x, y, iv, rcount=12, ccount=12, color="white", linewidth=0.5, alpha=0.6)
    ticks = [(d, t) for d, t in (
        (14, "2w"), (30, "1m"), (91, "3m"), (182, "6m"), (365, "1y"), (730, "2y")
    ) if maturities[0] <= d / 365 * 1.001 and d / 365 <= maturities[-1]]
    ax.set_yticks([np.log(d / 365) for d, _ in ticks], [t for _, t in ticks])
    ax.set_xlabel("Moneyness (ATM std. devs)", color=MUTED, fontsize=9.5, labelpad=8)
    ax.set_ylabel("Time to expiry (log scale)", color=MUTED, fontsize=9.5, labelpad=8)
    ax.tick_params(colors=MUTED, labelsize=9)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color=GRID, linewidth=0.8)
    ax.view_init(elev=24, azim=-52)
    bar = figure.colorbar(mesh, ax=ax, shrink=0.55, pad=0.08)
    bar.set_label("Implied volatility (%)", color=MUTED, fontsize=9.5)
    bar.ax.tick_params(colors=MUTED, labelsize=9, length=0)
    bar.outline.set_visible(False)
    return figure


def plot_forecasts(
    forecasts: pd.DataFrame,
    ticker: str = "SPY",
    models: Sequence[str] = ("HAR-RV", "Ridge (pooled)"),
    days: int = 252,
) -> Figure:
    """Recent forecasts against realized vol, and each model's cumulative gain on EWMA.

    The lower panel sums (EWMA QLIKE - model QLIKE), averaged across assets each day,
    over the whole out-of-sample period. A rising line means the model is beating EWMA.
    """
    figure = _figure(11, 7.4, "Out-of-sample realized volatility forecasts")
    top, bottom = figure.subplots(2, 1, height_ratios=[1.15, 1])

    recent = forecasts.xs(ticker, level="ticker").dropna(subset=["realized"]).iloc[-days:]
    top.plot(
        recent.index, annualized_vol(recent["realized"]), linestyle="none", marker="o",
        markersize=3.5, color="#a8a8a8", label="Realized (next period)",
    )
    for model in models:
        top.plot(
            recent.index, annualized_vol(recent[model]), color=MODEL_COLORS[model],
            linewidth=2, label=model,
        )
    _style(top, f"{ticker}, last {len(recent)} forecast dates", "", "Annualized volatility (%)")
    top.set_ylim(0, 1.2 * top.get_ylim()[1])  # room for the legend
    top.legend(frameon=False, fontsize=9, labelcolor=MUTED, ncols=3, loc="upper right")

    losses = observation_losses(forecasts).groupby(level="date").mean()
    for model, color in MODEL_COLORS.items():
        gain = (losses["EWMA"] - losses[model]).cumsum()
        bottom.plot(gain.index, gain, color=color, linewidth=2, label=model)
    bottom.axhline(0, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    bottom.annotate(
        "EWMA baseline", (losses.index[-1], 0), xytext=(0, 5), textcoords="offset points",
        ha="right", fontsize=9, color=MUTED,
    )
    _style(
        bottom, "Cumulative QLIKE gain over EWMA, average of all assets (higher is better)",
        "Forecast date", "Cumulative gain",
    )
    bottom.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")
    for ax in (top, bottom):
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    return figure


# ------------------------------------------------------------- version 2 figures

HOLD = "#9a9a9a"  # buy-and-hold, and anything realized after the fact
ORANGE = "#f47230"


def _monthly(series: pd.Series) -> pd.Series:
    return series.groupby(series.index.to_period("M")).mean().to_timestamp()


def plot_vrp(premium: pd.DataFrame, model: str = "HAR-RV") -> Figure:
    """VIX against the volatility that followed, and the premium ex post and ex ante.

    Monthly averages of daily values, in annualized volatility points.
    """
    data = premium.dropna(subset=["realized"])
    implied = 100 * np.sqrt(data["implied"])
    realized = 100 * np.sqrt(data["realized"])
    expected = 100 * np.sqrt(data[f"expected_{model}"])
    figure = _figure(11, 6.4, "Options price more volatility than usually follows")
    top, bottom = figure.subplots(2, 1, sharex=True, height_ratios=(1.25, 1))
    top.plot(_monthly(realized), color=HOLD, linewidth=1.4, label="Realized over the next 21 days")
    top.plot(_monthly(implied), color=BLUE, linewidth=1.8, label="VIX")
    _style(top, "SPY: implied (VIX) and subsequently realized volatility, monthly averages",
           ylabel="Annualized volatility (%)")
    top.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper right")
    bottom.axhline(0, color=AXIS, linewidth=1)
    bottom.plot(_monthly(implied - realized), color=HOLD, linewidth=1.4,
                label="Ex post: VIX minus realized")
    bottom.plot(_monthly(implied - expected), color=ORANGE, linewidth=1.8,
                label=f"Ex ante: VIX minus {model} forecast")
    _style(bottom, "Variance risk premium in volatility points", ylabel="Vol points")
    bottom.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="lower left")
    bottom.xaxis.set_major_locator(mdates.YearLocator(2))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return figure


def plot_straddles(trades: pd.DataFrame) -> Figure:
    """Hedged short-straddle P&L against the Ito term, and its cumulative sum."""
    pnl, ito = 100 * trades["pnl"], 100 * trades["ito"]
    figure = _figure(11, 4.6, "Selling volatility: the Ito term explains the hedged P&L")
    left, right = figure.subplots(1, 2, width_ratios=(1, 1.5))
    edge = float(max(abs(pnl).max(), abs(ito).max())) * 1.05
    left.plot([-edge, edge], [-edge, edge], color=AXIS, linewidth=1)
    left.scatter(ito, pnl, s=16, color=BLUE, alpha=0.7, edgecolors="white", linewidths=0.4)
    corr = trades["pnl"].corr(trades["ito"])
    left.text(0.03, 0.97, f"correlation {corr:.3f}\n{len(trades)} monthly trades",
              transform=left.transAxes, va="top", fontsize=9, color=MUTED)
    _style(left, "Per trade, % of spot", r"Ito term $\frac{1}{2}\sum\Gamma S^2(\sigma_i^2\,dt - r^2)$ (%)",
           "Hedged P&L (%)")
    cumulative = pnl.cumsum()
    right.plot(cumulative.index, cumulative, color=BLUE, linewidth=1.8)
    worst_per_year = pnl.groupby(pnl.index.year).idxmin()
    for date in pnl.loc[worst_per_year].nsmallest(3).index:
        right.annotate(f"{date:%b %Y}", (date, cumulative.loc[date]), xytext=(0, -16),
                       textcoords="offset points", ha="center", fontsize=8.5, color=MUTED)
    _style(right, "Cumulative P&L of one straddle a month, before costs",
           ylabel="Sum of % of spot")
    right.xaxis.set_major_locator(mdates.YearLocator(4))
    right.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return figure


def plot_vol_target(
    strategies: pd.DataFrame, weekly: pd.DataFrame, models: Sequence[str] = ("HAR-RV",)
) -> Figure:
    """Drawdowns of volatility-targeted SPY against buy-and-hold, and the weights."""
    colors = {"HAR-RV": BLUE, "GJR-GARCH": ORANGE}
    figure = _figure(11, 6.0, "Volatility targeting cut drawdowns, not risk-adjusted returns")
    top, bottom = figure.subplots(2, 1, sharex=True, height_ratios=(1.3, 1))

    def drawdown(excess: pd.Series) -> pd.Series:
        wealth = (1 + excess + weekly["rf"]).cumprod()
        return 100 * (wealth / wealth.cummax() - 1)

    top.plot(drawdown(weekly["spy"] - weekly["rf"]), color=HOLD, linewidth=1.4,
             label="Buy and hold SPY")
    for model in models:
        top.plot(drawdown(strategies[model]["excess"]), color=colors[model], linewidth=1.6,
                 label=f"15% target, {model}")
    _style(top, "Drawdown from the previous peak, weekly, after 2 bp costs", ylabel="%")
    top.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="lower left")
    for model in models:
        bottom.plot(strategies[model]["weight"], color=colors[model], linewidth=1.1)
    bottom.axhline(1, color=AXIS, linewidth=1)
    _style(bottom, "Weight in SPY (cap 1.5)", ylabel="Weight")
    bottom.xaxis.set_major_locator(mdates.YearLocator(2))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return figure
