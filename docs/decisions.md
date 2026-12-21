# Design decisions

Version 1 choices were made before this log existed. Each is recorded with the reason given at the time;
the owner confirms or corrects the reason in Phase A. Entries marked *after results* were changed once
results had been seen, so they are in-sample.

## Version 1 (reasons confirmed 21 Dec 2026)

| # | Decision | Choice | Reason |
|---|---|---|---|
| 1 | Underlying for the surface | SPY options (Yahoo Finance snapshot, 17 Dec 2026) | Most liquid listed option chain with free data. |
| 2 | Quote filters | Drop no bid, spread above 50% of mid, open interest below 10 | Remove stale and untradeable quotes before fitting. |
| 3 | Forward price | Implied from put-call parity near the money | Includes dividends without a dividend forecast. |
| 4 | Option side | Out-of-the-money puts below the forward, calls above | Out-of-the-money quotes are the liquid ones and avoid early-exercise premium. |
| 5 | Delta trim | Drop options with \|delta\| below 0.05, applied after the liquidity filters of decision 2 (*after results*, chosen on one day) | A data-hygiene rule: far-wing quotes that pass the liquidity filters still carry little information and large relative noise. Kept as the baseline; because it was set after seeing one day's fits, its effect is reported as a sensitivity check in Step 6 rather than re-tuned. |
| 6 | Surface model | Raw SVI per expiry, fitted shortest first with calendar and density penalties | Standard parametric smile with checkable no-arbitrage conditions. |
| 7 | Exercise style | European Black-Scholes inversion for SPY's American options | Computational simplicity and fast closed-form calibration. Known limitation: omits the early-exercise premium, which biases implied volatility up; small here because only out-of-the-money options are used, and the likely cause of misses up to 0.6 vol points at one year. Step 6 evaluates SPX (European, the VIX's own underlying). |
| 8 | Realized variance proxy | Squared overnight return plus Garman-Klass range | Free intraday history is too short; far less noisy than squared returns. |
| 9 | Assets | SPY, QQQ, IWM, XLF, XLK | Liquid ETFs that move together, for pooled models. |
| 10 | Validation | Rolling 1,000-day window, refit every 21 days, purged training rows | Strictly out of sample. |
| 11 | Loss functions | QLIKE (main) and RMSE in vol points | QLIKE is robust to noise in the variance proxy (Patton, 2011). |
| 12 | Models | EWMA, HAR-RV, pooled Ridge (penalty chosen on the last fifth of each training window), pooled gradient boosting (settings fixed in advance) | Classical benchmarks against pooled ML (Zhang et al.). Gradient boosting's settings are deliberately conservative and fixed ex ante, to avoid overfitting noisy variance targets and any test-set tuning leakage. |
| 13 | Forecast cap | Limit forecasts to the range of realized variance in the training window (*after results*: Ridge forecast over 600% in March 2020) | Post-hoc, so flagged: in version 2 the uncapped results are primary and the capped ones a robustness check. Note: models already work in log variance, and the cap already uses only the training window, so neither is a new fix. |
| 14 | Significance | Diebold-Mariano on cross-sectionally averaged daily losses, multiple-comparison adjustment | The ETFs move together, so their losses are not independent. |

## Version 2

| # | Decision | Choice | Reason |
|---|---|---|---|
| 15 | Gradient boosting | Keep it with its ex-ante settings (option c); run one sensitivity check with a time-ordered validation block, reported beside the main result, never replacing it | Tuning after seeing a model lose would be test-set leakage. The check only answers whether conservative settings left major accuracy (for example in volatility spikes) on the table. |
| 16 | Forecast cap in version 2 | No new fix: uncapped forecasts are primary, capped forecasts a robustness check; no input clipping | Keeps the baseline honest: any new fix would be chosen after seeing the March 2020 failure. |
| 17 | Gradient boosting sensitivity grid (frozen 21 Dec 2026, before running) | 8 combinations: learning rate {0.05, 0.1} x leaves {8, 31} x minimum leaf size {100, 20}; other settings as decision 12. Chosen in every refit by QLIKE on the last fifth of the training window, fitted on the part before it with the h-day purge (Ridge's scheme). Reported beside the fixed-settings model on uncapped forecasts, at 1 and 5 days, never replacing it | Well-scoped and conservative; answers only whether the fixed settings left major accuracy on the table. |
| 18 | GARCH variants (frozen 21 Dec 2026) | Run GARCH(1,1), GJR-GARCH(1,1,1) and EGARCH(1,1,1) regardless; Step 3 diagnostics (ARCH-LM, Ljung-Box on squared returns, Engle-Ng sign bias, autocorrelation decay of absolute returns) are purely descriptive | No choice is left for the data to influence, so there is no snooping risk. |
| 19 | GARCH error distribution | Gaussian quasi-maximum likelihood | Only variance forecasts are scored, not densities, VaR or ES: Gaussian QML gives consistent conditional-variance parameters even with fat tails, runs faster and avoids Student-t convergence failures in 1,000-day windows. Student-t is the natural extension if tail-risk scoring is ever added. |
| 20 | GARCH implementation | `arch` library in the walk-forward; one hand-written GARCH(1,1) log-likelihood, with a unit test checking its estimates agree with `arch` | Reliable, fast pipeline, plus a likelihood derivable and explainable in an interview. |
| 21 | GARCH window and refits | Same 1,000-day rolling window and 21-day refits, each ETF fitted separately on close-to-close returns | Exact like-for-like comparison on identical evaluation days. |
| 22 | Realized GARCH | Not built; mentioned as a limitation and future extension (Hansen, Huang and Shek, 2012) | It bridges return-based GARCH and realized-measure models, but its joint measurement-equation likelihood adds scope and optimization risk out of proportion to Phase B. |
| 23 | GARCH optimizer failures (*after results*: 2 of 1,075 EGARCH refits failed, flag 4) | For every GARCH model: if the default fit does not converge, refit from a fixed list of starting values and keep the converged fit with the highest likelihood; if none converges, reuse that asset's previous refit parameters. Uses each window's own likelihood only, never test losses | A numerical optimization fix, not a modelling tweak. Decided after seeing the failures, so flagged. |
| 23a | Amendment to 23 (*after results*: the rule picked absurd fits for IWM in Aug-Sep 2026) | Every GARCH-family fit runs with an iteration limit of 5,000 instead of arch's 100; the rule is otherwise unchanged | arch's convergence flag was unreliable at 100 iterations: sensible fits (log-likelihood about -1,690) stopped at the limit, while an absurd one (-1,083,768) was flagged converged. With 5,000 iterations the sensible fits converge and win on likelihood. A numerical setting only; fits that already converged are unaffected. |
| 24 | Implied-variance cross-check (Step 6) | One day only: model-free 30-day implied variance from the 17 Dec 2026 SPY SVI surface against that day's VIX close, plus the Breeden-Litzenberger density from the same surface; no new option download | No need to add data: one extra date adds little, and the gap's SPY-vs-SPX component is already flagged (decision 7). |
| 25 | Realized variance in the VRP (Step 7) | Sum of squared daily close-to-close log returns of SPY over the next 21 trading days, annualized | Matches how a variance swap settles, which is what the VIX prices. (Owner accepted the recommendation.) |
| 26 | Ex-post and ex-ante VRP (Step 7) | Both: VIX^2 minus realized (ex post) and VIX^2 minus a walk-forward 21-day variance forecast (ex ante, after Bollerslev, Tauchen and Zhou, 2009) | The most complete, and the ex-ante measure is what connects the surface half and the forecasting half of the project. |
| 27 | Ito hedging check (Step 5) | Simulate a daily delta-hedged short 30-day at-the-money SPY straddle priced at the VIX, 2005-2026, and compare its P&L with the Ito term 1/2 Gamma S^2 (sigma_implied^2 - sigma_realized^2) dt; state that the VIX overstates at-the-money volatility because of the skew | Loops back to the Math for FE coursework. |
| 28 | Ex-ante VRP forecasts (frozen 21 Dec 2026, before running) | 21-day walk-forward for every model (same window, refits, uncapped primary and capped robustness); all reported; HAR-RV is the headline | The headline follows Bollerslev, Tauchen and Zhou's choice of model, fixed by the literature rather than by our results. (Owner accepted the recommendation.) |
| 29 | Straddle hedge volatility | Delta-hedge at the implied volatility (VIX at entry) | The textbook case: the hedging P&L then equals 1/2 sum Gamma S^2 (sigma_implied^2 - sigma_realized^2) dt with Gamma at implied volatility, the cleanest test of the Ito result. (Owner accepted the recommendation.) |
| 30 | Straddle mechanics | Sell one 21-trading-day straddle struck at the forward, priced by Black-Scholes at the VIX, 13-week T-bill rate, zero dividends; hedge daily at the close; roll every 21 days without overlap; P&L per $1 of SPY; no costs. VRP: VIX^2 vs 252/21 x sum of the next 21 squared SPY close-to-close returns, daily 2005-2026, Newey-West (21 lags) for the mean | Simple, standard and fixed before any number is seen. (Owner accepted the recommendation.) |
| 31 | Vol-targeting forecasts (frozen 21 Dec 2026, before running) | Every model reported; HAR-RV is the headline | Connects Phase D to the forecasting comparison and stays consistent with decision 28; shows whether Ridge's or GJR's lower QLIKE translates into better risk-adjusted returns or only lower forecast loss. |
| 32 | Target volatility | 15% annualized | A clean, standard institutional equity target slightly below SPY's long-run 18-20%, without shrinking average exposure as much as 10%. |
| 33 | Leverage cap | Weight capped at 1.5 (floor 0) | Captures Moreira and Muir's mechanism in calm regimes without assuming frictionless 2x margin borrowing. |
| 34 | Rebalancing | Weekly: at every fifth close, weight = min(0.15 / sqrt(252 x 5-day forecast), 1.5), held for the next 5 days; the rest earns the 13-week T-bill rate | Matches the 5-day horizon evaluated in Phases A and B, avoids daily turnover, and still reacts within a week to spikes like March 2020, where monthly rebalancing is too slow. |
| 35 | Costs and success test | 2 bp per unit of weight change. Primary: alpha of weekly strategy excess returns on SPY excess returns, Newey-West t (4 lags) above 2 (Moreira and Muir's test). Secondary: Sharpe difference (Ledoit-Wolf 2008 test with HAC), maximum drawdown, turnover. Same weeks for every strategy and for buy-and-hold. | 2 bp is a reasonable institutional friction for SPY; the test is the one the literature uses. (Test accepted as proposed.) |
| 36 | README framing (Phase E) | One story: surface -> model-free implied variance -> variance risk premium -> realized-volatility forecasts -> economic value | Shows the two halves of version 1 are now bridged together. |

**Library bug found 21 Dec 2026 (not a decision):** `arch` 9.0.0 forecasts EGARCH wrongly whenever the fitted alpha is negative (allowed in EGARCH): the one-step forecast exceeded the model's own fitted variance by a factor of 5,000 to 48,000 (XLK, window to 27 Jul 2017: fitted volatility 9.9%, forecast 683%). 12 of 1,075 EGARCH refits had alpha < 0. GARCH and GJR forecasts match their fitted variance exactly. EGARCH forecasts are therefore computed with our own recursion from `arch`'s estimated parameters, tested against `arch`'s fitted variance.

### Decision 13 in practice: uncapped (primary) against capped (robustness)

Walk-forward rerun on 21 Dec 2026, five ETFs, 4,501 test days:

| Model | QLIKE 1-day, uncapped / capped | RMSE 1-day (vol pts), uncapped / capped | QLIKE 5-day, uncapped / capped | RMSE 5-day, uncapped / capped |
|---|---|---|---|---|
| EWMA | 0.450 / 0.450 | 10.7 / 10.7 | 0.313 / 0.313 | 9.1 / 9.1 |
| HAR-RV | 0.380 / 0.381 | 9.8 / 9.8 | 0.266 / 0.267 | 8.3 / 8.4 |
| Ridge (pooled) | **0.350** / 0.350 | **13.0** / 9.5 | **0.245** / 0.248 | 8.8 / 8.1 |
| Gradient boosting | 0.398 / 0.398 | 10.4 / 10.4 | 0.303 / 0.303 | 9.1 / 9.1 |

- QLIKE rankings and the Diebold-Mariano conclusions do not depend on the cap: Ridge beats EWMA at both horizons (Holm p 0.008 and below 0.001) and beats HAR-RV at 5 days (p 0.005) but not at 1 day (p 0.17).
- RMSE does: uncapped, Ridge has the worst 1-day RMSE of all four models (13.0 against EWMA's 10.7), driven by forecasts up to 687% annualized volatility (IWM, 16 March 2020). QLIKE barely punishes over-prediction; RMSE does. The headline "Ridge is best" holds on QLIKE only.

### Decision 17 result: gradient boosting sensitivity check (run 21 Dec 2026, uncapped)

The fixed-settings model's forecasts were checked identical to the earlier run after the refactor.

| | QLIKE 1-day | RMSE 1-day (vol pts) | QLIKE 5-day | RMSE 5-day |
|---|---|---|---|---|
| Fixed settings (primary) | **0.398** | 10.4 | 0.303 | 9.1 |
| Tuned on validation block | 0.405 | 10.3 | **0.300** | 9.0 |
| Diebold-Mariano, fixed vs tuned (Holm, 10 pairs) | fixed better, p 0.040 | | no difference, p 1.00 | |

- Tuning does not help: slightly worse at 1 day (significant), indistinguishable at 5 days. Against Ridge, the tuned version still loses at both horizons (Holm p 0.021 and 0.003).
- Chosen settings: the 8-leaf trees were picked in 199 of 215 refits at 1 day and 187 of 215 at 5 days; the most common choice (lr 0.05, 8 leaves, minimum leaf 20) differs from the fixed settings only in minimum leaf size. The fixed settings were not underfitting.
- Descriptive only (not part of the frozen check): QLIKE on the 5% highest realized-variance days is 2.41 fixed vs 2.55 tuned at 1 day, 2.76 vs 2.69 at 5 days; Ridge (1.54, 1.87) and HAR-RV are far better in spikes than either. Tuning leaves no spike accuracy on the table.
- Conclusion: the fixed settings stay; the "nonlinearity does not help" result is robust to tuning.
- Holm p-values here cover 10 model pairs instead of 6, so they are slightly larger than in the 4-model table.

### Phase B result: GARCH family in the walk-forward (run 21 Dec 2026, decisions 18-23a)

Checks: GARCH and GJR forecasts identical across all runs (so the iteration limit changed no converged fit); all forecasts finite (EGARCH 3-114% volatility); refits obtained by default fit in 1,075 of 1,075 (GARCH, GJR) and 1,074 of 1,075 (EGARCH, one restart). Same 4,501 test days x 5 ETFs as the other models.

| Model | QLIKE 1-day | RMSE 1-day | QLIKE 5-day | RMSE 5-day | QLIKE, top-5% days, 1-day / 5-day |
|---|---|---|---|---|---|
| EWMA | 0.450 | 10.7 | 0.313 | 9.1 | 2.61 / 2.56 |
| HAR-RV | 0.380 | 9.8 | 0.266 | 8.3 | 1.86 / 2.11 |
| Ridge (pooled) | **0.350** | 13.0 | **0.245** | 8.8 | 1.54 / **1.87** |
| Gradient boosting | 0.398 | 10.4 | 0.303 | 9.1 | 2.41 / 2.76 |
| GARCH(1,1) | 0.391 | 9.9 | 0.279 | 8.3 | 1.73 / 2.17 |
| GJR-GARCH | 0.367 | **9.6** | 0.262 | **7.9** | **1.51** / 1.91 |
| EGARCH | 0.387 | 9.7 | 0.283 | 8.4 | 1.76 / 2.07 |

Uncapped (primary). Holm adjustment now over 21 model pairs.

- GJR-GARCH is the best return-based model: lowest RMSE at both horizons, best 1-day QLIKE on spike days, and statistically indistinguishable from HAR-RV (p 1.00 at both horizons) even though it sees only daily closes.
- Ridge still has the lowest QLIKE; it beats GJR at 1 day (Holm p 0.049), not at 5 days (p 0.29).
- GJR beats EGARCH at 1 day (Holm p 0.013). GJR vs GARCH: p 0.04 raw at 1 day, not significant after Holm.
- Diagnostics (descriptive, decision 18): ARCH-LM and Ljung-Box reject no-ARCH for all five ETFs (p < 0.001); the Engle-Ng test rejects a symmetric GARCH for all five (p < 0.001), the leverage effect GJR captures; |r| autocorrelation is 0.2-0.3 at one month and 0.05-0.1 at six months (XLF 0.19), with GARCH persistence 0.975-0.985: long memory that a single GARCH decay rate cannot match, which motivates HAR.

### Decision 24 result: SVI model-free 30-day variance vs VIX (17 Dec 2026)

- Model-free 30-day volatility from the SPY SVI surface: **19.78%** (variance-swap strike -2E[ln(S_T/F)]/T per slice, density and Carr-Madan forms equal to 4 decimals, interpolated in total variance between the 29- and 36-day expiries). 30-day ATM volatility from the same surface: 17.13%; the 2.6-point difference is the skew's contribution.
- VIX close: **20.38%**; gap 0.6 points. The VIX traded 20.05-22.76 that day and the snapshot was taken at 13:31 New York, so the gap is inside the VIX's own intraday range and cannot be separated from the SPY-vs-SPX difference (decision 7) with one day.
- Wings: on quoted strikes only the 30-day volatility is 18.47%; SVI's extrapolated wings beyond the quotes carry 12.9% of the variance. The VIX's own strike truncation has the same issue.
- Every slice's density has mass 1 and E[S_T/F] = 1 to 4 decimals (martingale check).

Proxy check for Step 7 (descriptive): over 2005-2026 the range-based RV proxy averages 1.025 times squared SPY close-to-close returns (21-day sums: median ratio 1.05, correlation 0.985), so forecasts of the proxy are forecasts of variance-swap variance up to a 2-5% level difference.

### Step 7 (ex post) and Step 5 results (run 21 Dec 2026, decisions 25, 27, 29, 30)

Ex-post VRP, VIX^2 minus SPY realized variance over the next 21 trading days, daily 3 Jan 2005 to 16 Nov 2026 (5,503 days):
- Mean VIX^2 0.0437 (20.9% vol), mean realized 0.0359 (18.9%); **mean VRP 0.0079, Newey-West t = 2.36**; positive on 84% of days; VIX minus realized volatility averages 3.5 points.
- Negative years: 2008 (-0.040), 2020 (-0.013), 2018 (-0.0005). Worst days: late February to early March 2020 (about -0.7), when realized variance over the next month far exceeded the VIX.

Delta-hedged short straddles (263 non-overlapping 21-day trades, Jan 2005 to Nov 2026):
- **Ito check: P&L and the Gamma-weighted variance spread have correlation 0.985**, slope 0.91, intercept 0.001; the gap is discrete daily hedging and higher-order terms.
- Mean P&L 0.80% of spot per trade (t = 9.5), hit rate 82%, premium collected 4.4% of spot on average; annualized Sharpe 2.0 before costs.
- Losses concentrate in crises: entries 4 Sep 2008 (-7.1%), 11 Mar 2020 (-6.1%), 3 Oct 2008 (-5.4%), 8 Jan 2018 (-4.6%, Volmageddon), 4 Aug 2011 (-3.3%); maximum drawdown of cumulative per-$1 P&L 15.4%.
- Caveats: pricing at the VIX overstates what an at-the-money seller collects (on 17 Dec 2026 the SVI surface put 30-day ATM vol 2.6 points below the model-free level); no bid-ask, margin or hedging costs; returns are negatively skewed (frequent small gains, rare large losses), a risk the Sharpe ratio understates.

### Step 7 (ex ante) result: VIX^2 minus walk-forward 21-day forecasts (decision 28; HAR-RV headline)

21-day walk-forward, all models, uncapped (capped in brackets): QLIKE EWMA 0.370, HAR-RV 0.325 (0.327), Ridge 0.309 (0.316), gradient boosting 0.441 (worse than EWMA at this horizon), GARCH 0.326, GJR 0.323, EGARCH 0.354. GARCH refits: all default except one EGARCH restart.

Ex-ante VRP on SPY, 24 Feb 2009 to 16 Nov 2026 (4,461 days; starts later than ex post because the walk-forward needs a 1,000-day window):

| Measure | Mean (variance) | Newey-West t | Positive days | Corr. with ex post |
|---|---|---|---|---|
| Ex post (same sample) | 0.0105 | 3.5 | 85% | 1 |
| **HAR-RV (headline)** | **0.0074** | **7.0** | 76% | 0.10 |
| Ridge | 0.0094 | 8.0 | 83% | 0.15 |
| GJR-GARCH | 0.0095 | 8.6 | 82% | 0.15 |
| GARCH(1,1) | 0.0089 | 10.3 | 78% | 0.15 |
| EGARCH | 0.0121 | 7.3 | 77% | 0.20 |
| EWMA | 0.0089 | 5.5 | 86% | -0.11 |
| Gradient boosting | 0.0093 | 4.4 | 81% | 0.06 |

- The ex-ante premium is far more precisely estimated than the ex-post one (t 7.0 against 3.5 on the same days): subtracting a forecast instead of the realized outcome removes the unforecastable variance surprise, which is what makes the ex-post measure noisy.
- Every model gives a positive, significant premium; the level ranges 0.0074-0.0121 depending on the model, so the premium's size is model-dependent but its sign is not.
- HAR's ex-ante VRP is negative on 24% of days, mostly 2023 (year mean -0.0045), when the VIX sat below forecast realized variance. Its forecasts are of the range-based proxy, which runs 2-5% above squared returns, so they understate the ex-ante premium slightly.
- Ex-ante and ex-post VRP are nearly uncorrelated (0.10): the realized surprise dominates month to month.

### Phase D result: volatility targeting on SPY (run 21 Dec 2026, decisions 31-35)

899 weekly rebalances, 30 Jan 2009 to 7 Dec 2026, 5-day walk-forward forecasts (uncapped), 2 bp costs, excess returns over the T-bill:

| Strategy | Mean % | Vol % | Sharpe | Alpha %/yr | Alpha t (NW) | Beta | Sharpe diff p | Max DD % | Avg weight | Turnover/yr |
|---|---|---|---|---|---|---|---|---|---|---|
| Buy and hold | 13.6 | 16.4 | 0.83 | - | - | 1 | - | -27.4 | 1.00 | 0.06 |
| **HAR-RV (headline)** | 11.3 | 13.6 | 0.83 | 0.88 | **0.69** | 0.76 | 0.97 | -22.0 | 1.05 | 7.2 |
| EWMA | 11.5 | 14.5 | 0.80 | 0.57 | 0.40 | 0.80 | 0.72 | -21.6 | 1.08 | 3.1 |
| Ridge | 11.0 | 13.8 | 0.80 | 0.46 | 0.35 | 0.77 | 0.72 | -22.0 | 1.06 | 6.7 |
| Gradient boosting | 10.6 | 14.0 | 0.76 | -0.07 | -0.05 | 0.78 | 0.42 | -22.8 | 1.07 | 8.6 |
| GARCH(1,1) | 11.2 | 14.2 | 0.79 | 0.46 | 0.34 | 0.79 | 0.69 | -19.6 | 1.06 | 6.6 |
| GJR-GARCH | 11.3 | 14.0 | 0.81 | 0.80 | 0.56 | 0.77 | 0.84 | -18.5 | 1.08 | 7.6 |
| EGARCH | 11.2 | 13.8 | 0.81 | 0.65 | 0.50 | 0.77 | 0.84 | -17.9 | 1.06 | 7.7 |

- **Primary test fails for every model: no alpha is significant (largest t = 0.69, HAR-RV).** Sharpe ratios equal buy-and-hold's (p 0.97 for HAR). Over 2009-2026 on SPY, volatility targeting did not earn the Moreira-Muir alpha; this is consistent with the out-of-sample critiques of the strategy (Cederburg, O'Doherty, Wang and Yan, 2020).
- What it did deliver is risk control: volatility 13.6-14.5% against 16.4%, and maximum drawdown cut from 27.4% to 17.9-22.8%, best with the asymmetric GARCH models.
- Better forecasts did not translate into better returns: Ridge has the lowest QLIKE but a lower alpha than HAR or GJR; the ranking of models by forecast loss does not carry over to economic value.
- The average weight is about 1.05, not below 1: SPY's volatility was often under 15% after 2009, so the strategy was levered (at the 1.5 cap 14% of the time) in calm markets and cut to 0.2-0.3 in March 2020 (weight 1.30 into the week of 18 Feb 2020, 0.29 by 10 Mar).
- Sample caveat: the test period starts in 2009 because of the 1,000-day estimation window, so it excludes 2008, where volatility targeting historically helps most. Frozen in advance, so not changed.
