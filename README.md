# Arbitrage-free volatility surface and realized volatility forecaster

This Python project does two things with equity index volatility:

1. **Implied volatility surface.** It turns a raw SPY option chain into an SVI surface checked for butterfly and calendar arbitrage.
2. **Realized volatility forecasts.** It compares EWMA, HAR-RV, pooled Ridge and gradient boosting on five ETFs, strictly out of sample.

**Start here:** [the walkthrough notebook](notebooks/demo_walkthrough.ipynb) shows every result with its saved output.

![Fitted SVI implied volatility surface](docs/images/surface.png)

## Results

### Volatility surface

SPY, 17 December 2026, 27 expiries from 1 day to 2.1 years:

| | Each expiry fitted separately | With calendar constraint |
|---|---|---|
| Butterfly violations | 0 | **0** |
| Neighbouring expiries that cross (of 26) | 19 | **0** |
| Median fit error (vol points) | 0.11 | **0.11** |

Both checks run out to log-moneyness of ±20, far beyond the quoted strikes.

### Volatility forecasts

Five ETFs (SPY, QQQ, IWM, XLF, XLK), 4,501 test days from January 2009 to December 2026. Lower is better.

| Model | QLIKE, 1-day | RMSE, 1-day | QLIKE, 5-day | RMSE, 5-day |
|---|---|---|---|---|
| EWMA | 0.450 | 10.7 | 0.313 | 9.1 |
| HAR-RV | 0.381 | 9.8 | 0.267 | 8.4 |
| **Ridge (pooled)** | **0.350** | **9.5** | **0.248** | **8.1** |
| Gradient boosting (pooled) | 0.398 | 10.4 | 0.303 | 9.1 |

RMSE is in annualized volatility points. Diebold-Mariano tests on QLIKE, adjusted for multiple comparisons, show that:

- Ridge beats EWMA at both horizons.
- Ridge beats HAR-RV at five days (p = 0.005), but not significantly at one day (p = 0.15).
- Gradient boosting does not significantly beat EWMA at either horizon.

![Out-of-sample forecasts and cumulative gain over EWMA](docs/images/forecasts.png)

## Quick start

Requires Python 3.11 or later. The results above were produced with Python 3.15 on Windows.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,notebook]"
python -m pytest
```

The tests do not use the network. To re-run the notebook, which takes about three minutes:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/demo_walkthrough.ipynb
```

Market data is not stored in the repository. The first run downloads it from Yahoo Finance into `data/raw/`, and later runs use that copy. A new download gives different quotes, so surface results will not match the table exactly.

To use the modules directly, from the repository root:

```python
from src.data_loader import build_composite_smile, load_option_chain
from src.svi import check_calendar_arbitrage, fit_svi_surface

snapshot = load_option_chain("SPY")  # refresh=True downloads new quotes
smile = build_composite_smile(snapshot)
fits = fit_svi_surface(smile.quotes)

report = check_calendar_arbitrage({T: fit.params for T, fit in fits.items()})
print(report.n_violations, report.by_pair())
```

## How it works

### Surface

1. **Filter** quotes with no bid, a spread above 50% of mid, or open interest below 10. Every drop is counted.
2. **Infer the forward price** from put-call parity near the money, so dividends are included.
3. **Invert Black-Scholes** for out-of-the-money options, using Newton-Raphson with Brent as the fallback. Options with a delta below 0.05 are then dropped.
4. **Fit raw SVI** from the shortest expiry to the longest. Penalties keep the implied density non-negative and stop total variance falling as expiry lengthens.

### Forecasts

- **Target:** variance from the overnight gap plus the Garman-Klass range estimator.
- **Validation:** models are refitted every 21 days on a rolling 1,000-day window. A training row is used only once its outcome was known.
- **Lookahead test:** a unit test rewrites all future prices and confirms that no earlier forecast changes.
- **Significance:** losses are averaged across ETFs each day before testing, because the ETFs move together.

## Project layout

```text
src/
  data_loader.py     Downloads, cache, quote filters, composite smile
  forward.py         Forward price from put-call parity
  black_scholes.py   Pricing, Greeks, implied volatility solver
  svi.py             SVI calibration and arbitrage checks
  vol_forecast.py    Forecasting models, walk-forward validation, loss tests
  plots.py           Figures
tests/               Unit tests for every module
notebooks/           Walkthrough with saved outputs
docs/images/         Figures used in this README
```

## Limitations

- **European pricing.** SPY options can be exercised early, but are priced here as if they cannot. This is the likely cause of misses of up to 0.6 vol points near the money at one year.
- **One surface snapshot.** The 0.05 delta cutoff was chosen on a single day, and one short-term interest rate is used for every expiry.
- **Daily data.** Realized variance comes from daily bars, which are noisier than 5-minute data.
- **A forecast limit added after the first run.** Fitted models are capped to the range in their training window, because Ridge had forecast over 600% volatility in March 2020. The cap improves Ridge's RMSE and barely changes its QLIKE. The notebook shows both versions.
- **One influential day.** The August 2015 flash crash supplies 29% of Ridge's one-day gain over EWMA. Ridge still ranks first without it.
- **Pooling is not isolated.** Ridge also has more inputs than HAR-RV, and the gradient boosting model was not tuned.

## References

- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*
- Gatheral and Jacquier (2014), *Arbitrage-Free SVI Volatility Surfaces*
- Lee (2004), *The Moment Formula for Implied Volatility at Extreme Strikes*
- Patton (2011), *Volatility Forecast Comparison Using Imperfect Volatility Proxies*
- Zhang, Zhang, Cucuringu and Qian, *Volatility Forecasting with Machine Learning and Intraday Commonality*

For research and education only. This is not investment advice.
