# Design decisions

Version 1 choices were made before this log existed. Each is recorded with the reason given at the time;
the owner confirms or corrects the reason in Phase A. Entries marked *after results* were changed once
results had been seen, so they are in-sample.

## Version 1 (to confirm)

| # | Decision | Choice | Reason (draft, to confirm) |
|---|---|---|---|
| 1 | Underlying for the surface | SPY options (Yahoo Finance snapshot, 17 Dec 2026) | Most liquid listed option chain with free data. |
| 2 | Quote filters | Drop no bid, spread above 50% of mid, open interest below 10 | Remove stale and untradeable quotes before fitting. |
| 3 | Forward price | Implied from put-call parity near the money | Includes dividends without a dividend forecast. |
| 4 | Option side | Out-of-the-money puts below the forward, calls above | Out-of-the-money quotes are the liquid ones and avoid early-exercise premium. |
| 5 | Delta trim | Drop options with \|delta\| below 0.05 (*after results*, chosen on one day) | Far wings were noisy. |
| 6 | Surface model | Raw SVI per expiry, fitted shortest first with calendar and density penalties | Standard parametric smile with checkable no-arbitrage conditions. |
| 7 | Exercise style | European pricing for SPY's American options | Simplicity; likely cause of misses up to 0.6 vol points at one year. |
| 8 | Realized variance proxy | Squared overnight return plus Garman-Klass range | Free intraday history is too short; far less noisy than squared returns. |
| 9 | Assets | SPY, QQQ, IWM, XLF, XLK | Liquid ETFs that move together, for pooled models. |
| 10 | Validation | Rolling 1,000-day window, refit every 21 days, purged training rows | Strictly out of sample. |
| 11 | Loss functions | QLIKE (main) and RMSE in vol points | QLIKE is robust to noise in the variance proxy (Patton, 2011). |
| 12 | Models | EWMA, HAR-RV, pooled Ridge, pooled gradient boosting (untuned) | Classical benchmarks against pooled ML (Zhang et al.). |
| 13 | Forecast cap | Limit forecasts to the training window's range (*after results*: Ridge forecast over 600% in March 2020) | Prevent explosive extrapolation. |
| 14 | Significance | Diebold-Mariano on cross-sectionally averaged daily losses, multiple-comparison adjustment | The ETFs move together, so their losses are not independent. |

## Version 2
