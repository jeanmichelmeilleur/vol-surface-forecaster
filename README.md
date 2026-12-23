# From the volatility surface to the variance risk premium

This Python project follows one thread through equity index volatility, from what options imply to what a trader can earn:

1. **Implied volatility surface.** A raw SPY option chain becomes an SVI surface with no butterfly or calendar arbitrage.
2. **Model-free implied variance.** The surface gives its own 30-day VIX-style volatility, checked against the VIX.
3. **Realized volatility forecasts.** EWMA, HAR-RV, the GARCH family and pooled machine learning are compared strictly out of sample on five ETFs.
4. **The variance risk premium.** Implied variance minus forecast realized variance, measured over 2005-2026, and earned by a delta-hedged option seller exactly as Ito's lemma predicts.
5. **Economic value.** The forecasts drive a volatility-targeting strategy, tested against a success criterion fixed before it was run.

Every modelling choice is logged in [`docs/decisions.md`](docs/decisions.md), with its reason and whether it was made before or after seeing results. **Start here:** [the walkthrough notebook](notebooks/demo_walkthrough.ipynb) shows every result with its saved output.

![Fitted SVI implied volatility surface](docs/images/surface.png)

## Results

### 1. Volatility surface

SPY, 17 December 2026, 27 expiries from 1 day to 2.1 years:

| | Each expiry fitted separately | With calendar constraint |
|---|---|---|
| Butterfly violations | 0 | **0** |
| Neighbouring expiries that cross (of 26) | 19 | **0** |
| Median fit error (vol points) | 0.11 | **0.11** |

Both checks run out to log-moneyness of ±20, far beyond the quoted strikes.

### 2. Model-free implied variance

A variance swap's fair strike is $-\frac{2}{T}E^Q[\ln(S_T/F)]$. The SVI density gives it directly, and the Carr-Madan integral of option prices agrees to four decimals. Interpolated to 30 days as the VIX is:

| 17 Dec 2026 | 30-day volatility |
|---|---|
| SVI surface, model-free | **19.78%** |
| SVI surface, at the money | 17.13% |
| VIX close (intraday range 20.05-22.76) | **20.38%** |

The 0.6-point gap is smaller than the VIX's own move that afternoon, and the snapshot was taken at 13:31. The skew adds 2.6 points over at-the-money volatility, and SVI's wings beyond the quoted strikes carry 13% of the variance.

### 3. Volatility forecasts

Five ETFs (SPY, QQQ, IWM, XLF, XLK), 4,501 test days from January 2009 to December 2026, refitted every 21 days on a rolling 1,000-day window. Lower is better.

| Model | Input | QLIKE, 1-day | RMSE, 1-day | QLIKE, 5-day | RMSE, 5-day |
|---|---|---|---|---|---|
| EWMA | range-based RV | 0.450 | 10.7 | 0.313 | 9.1 |
| HAR-RV | range-based RV | 0.380 | 9.8 | 0.266 | 8.3 |
| **Ridge (pooled)** | range-based RV | **0.350** | 13.0 | **0.245** | 8.8 |
| Gradient boosting (pooled) | range-based RV | 0.398 | 10.4 | 0.303 | 9.1 |
| GARCH(1,1) | daily closes | 0.391 | 9.9 | 0.279 | 8.3 |
| **GJR-GARCH** | daily closes | 0.367 | **9.6** | 0.262 | **7.9** |
| EGARCH | daily closes | 0.387 | 9.7 | 0.283 | 8.4 |

RMSE is in annualized volatility points. Forecasts are not capped; a version capped to the training range is reported as a robustness check. Diebold-Mariano tests on QLIKE, Holm-adjusted over all 21 pairs, show that:

- **Ridge** beats EWMA at both horizons, and HAR-RV at five days (p = 0.02) but not at one day (p = 0.55). It beats GJR-GARCH at one day (p = 0.049), not at five (p = 0.29). Its weak spot is March 2020: uncapped, it forecast up to 687% volatility, which gives it the worst one-day RMSE.
- **GJR-GARCH** uses only closing prices, yet is statistically tied with HAR-RV (p = 1.00) and beats EGARCH at one day (p = 0.01). Every ETF rejects a symmetric GARCH (Engle-Ng test, p < 0.001): the leverage effect.
- **Gradient boosting** does not beat EWMA at either horizon. A frozen tuning check did not help.

![Out-of-sample forecasts and cumulative gain over EWMA](docs/images/forecasts.png)

### 4. The variance risk premium

The premium is VIX² minus the variance SPY then realized over 21 trading days (ex post), or minus a walk-forward forecast of it (ex ante, after Bollerslev, Tauchen and Zhou, 2009). HAR-RV is the headline model, fixed before any result was seen.

| SPY, Feb 2009 - Nov 2026 | Mean (annualized variance) | Newey-West t | Days positive |
|---|---|---|---|
| Ex post | 0.0105 | 3.5 | 85% |
| **Ex ante, HAR-RV** | **0.0074** | **7.0** | 76% |
| Ex ante, other six models | 0.0089 to 0.0121 | 4.4 to 10.3 | 77% to 86% |

Subtracting a forecast instead of the outcome removes the unpredictable variance surprise, which doubles the t-statistic on the same days. The premium's sign does not depend on the model, but its size does.

![VIX against subsequently realized volatility, and the premium](docs/images/vrp.png)

**Earning it.** Sell a 21-day at-the-money straddle at the VIX each month and delta-hedge daily at that implied volatility. By Ito's lemma, the hedged P&L is $\frac{1}{2}\sum_t \Gamma_t S_t^2(\sigma_i^2\,dt - r_t^2)$. Over 263 trades from 2005 to 2026:

- Actual P&L and the Ito term have a **correlation of 0.985** (slope 0.91). The gap is daily rather than continuous hedging.
- Mean P&L is 0.80% of spot per month (t = 9.5), with 82% of trades winning.
- The losses are crises: September 2008 (-7.1%), March 2020 (-6.1%), February 2018 (-4.6%).

![Hedged straddle P&L against the Ito term](docs/images/straddles.png)

### 5. Economic value: volatility targeting

Hold SPY at weight $\min(0.15/\hat\sigma_t,\ 1.5)$, reset weekly from 5-day forecasts with 2 bp costs, the rest at the T-bill rate (Moreira and Muir, 2017). Success was fixed in advance as an alpha t-statistic above 2 against buy-and-hold.

| Weekly, 2009-2026 | Sharpe | Alpha per year (t) | Volatility | Max drawdown |
|---|---|---|---|---|
| Buy-and-hold SPY | 0.83 | - | 16.4% | -27.4% |
| **HAR-RV target** | 0.83 | 0.9% (0.69) | 13.6% | -22.0% |
| GJR-GARCH target | 0.81 | 0.8% (0.56) | 14.0% | -18.5% |
| Ridge target | 0.80 | 0.5% (0.35) | 13.8% | -22.0% |

**The pre-registered test fails for every model.** Volatility targeting cut volatility and drawdowns, but earned no significant alpha after 2009, consistent with Cederburg, O'Doherty, Wang and Yan (2020). Lower forecast loss did not mean higher returns either: Ridge has the best QLIKE but a lower alpha than HAR-RV or GJR-GARCH.

![Drawdowns and weights of the volatility-targeted strategy](docs/images/vol_target.png)

## Quick start

Requires Python 3.11 or later. The results above were produced with Python 3.15 on Windows.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,notebook]"
python -m pytest                 # 151 tests, no network needed
python scripts/run_v2.py         # every result above; about an hour the first time
python scripts/make_figures.py   # the version 2 figures
python -m nbconvert --to notebook --execute --inplace notebooks/demo_walkthrough.ipynb
```

Market data is not stored in the repository. The first run downloads it from Yahoo Finance into `data/raw/`, and later runs use that copy. A new download gives different option quotes, so surface results will not match the table exactly.

## How it works

### Surface

1. **Filter** quotes with no bid, a spread above 50% of mid, or open interest below 10. Every drop is counted.
2. **Infer the forward price** from put-call parity near the money, so dividends are included.
3. **Invert Black-Scholes** for out-of-the-money options, using Newton-Raphson with Brent as the fallback. Options with a delta below 0.05 are then dropped.
4. **Fit raw SVI** from the shortest expiry to the longest. Penalties keep the implied density non-negative and stop total variance falling as expiry lengthens.

### Forecasts

- **Target:** variance from the overnight gap plus the Garman-Klass range estimator. It averages 2.5% above squared close-to-close returns, with correlation 0.985 over 21-day windows.
- **GARCH family:** fitted by Gaussian quasi-maximum likelihood with the `arch` library. A hand-written GARCH(1,1) likelihood is tested to match it. `arch` 9.0.0 forecasts EGARCH wrongly when its alpha is negative, so EGARCH forecasts use our own recursion, tested against `arch`'s fitted variance.
- **Validation:** every model is refitted every 21 days on a rolling 1,000-day window. A training row is used only once its outcome is known, and unit tests rewrite future prices to confirm no earlier forecast changes.
- **Significance:** losses are averaged across ETFs each day before testing, because the ETFs move together.

## Project layout

```text
src/
  data_loader.py     Downloads, cache, quote filters, composite smile
  forward.py         Forward price from put-call parity
  black_scholes.py   Pricing, Greeks, implied volatility solver
  svi.py             SVI calibration, arbitrage checks, risk-neutral density
  vol_forecast.py    EWMA, HAR, Ridge, gradient boosting, walk-forward, loss tests
  garch.py           GARCH family, hand-written likelihood, diagnostics
  vrp.py             Model-free implied variance, variance risk premium
  hedging.py         Delta-hedged straddles and the Ito term
  vol_target.py      Volatility targeting, alpha and Sharpe tests
  plots.py           Figures
scripts/             Reproduce every version 2 result and figure
tests/               Unit tests for every module
notebooks/           Walkthrough with saved outputs
docs/                Decision log, plan, figures
```

## Limitations

- **One surface snapshot, on SPY rather than SPX.** SPY options are American but are priced as European, and the comparison with the VIX is one day. The premium's history therefore uses the VIX itself.
- **The test period starts in 2009,** because of the 1,000-day window, so it misses 2008 for the forecasts, the ex-ante premium and volatility targeting.
- **Straddles are priced at the VIX,** which includes the skew and so overstates what an at-the-money seller collects. There are no trading or margin costs.
- **Daily data.** Realized variance comes from daily bars, which are noisier than 5-minute data.
- **Choices made after seeing results** are flagged in the decision log: the 0.05 delta trim, the forecast cap (now a robustness check only) and the GARCH optimizer settings.
- **Not built:** Realized GARCH (Hansen, Huang and Shek, 2012), which joins return-based and realized-measure models.

## References

- Bollerslev, Tauchen and Zhou (2009), *Expected Stock Returns and Variance Risk Premia*
- Cederburg, O'Doherty, Wang and Yan (2020), *On the Performance of Volatility-Managed Portfolios*
- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*
- Demeterfi, Derman, Kamal and Zou (1999), *More Than You Ever Wanted to Know About Volatility Swaps*
- Engle and Ng (1993), *Measuring and Testing the Impact of News on Volatility*
- Gatheral and Jacquier (2014), *Arbitrage-Free SVI Volatility Surfaces*
- Glosten, Jagannathan and Runkle (1993), *On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks*
- Ledoit and Wolf (2008), *Robust Performance Hypothesis Testing with the Sharpe Ratio*
- Lee (2004), *The Moment Formula for Implied Volatility at Extreme Strikes*
- Moreira and Muir (2017), *Volatility-Managed Portfolios*
- Nelson (1991), *Conditional Heteroskedasticity in Asset Returns: A New Approach*
- Patton (2011), *Volatility Forecast Comparison Using Imperfect Volatility Proxies*
- Zhang, Zhang, Cucuringu and Qian, *Volatility Forecasting with Machine Learning and Intraday Commonality*

For research and education only. This is not investment advice.
