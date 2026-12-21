# Version 2 plan: one volatility project, tied to the MSc courses

Version 1 has two separate halves: an implied volatility surface (one day) and realized
volatility forecasts (history). Version 2 connects them through the variance risk premium,
adds the GARCH family, and judges forecasts by the portfolio decisions they drive.
Every modelling choice is made by the project owner and logged in `docs/decisions.md`;
evaluation rules are frozen in `docs/*_spec.json` before results are computed.

| Course | Where it appears |
|---|---|
| Futures & Options | Surface, delta-hedged option P&L, variance swaps, model-free implied variance |
| Mathematics for FE | Itô and the hedging-error formula, Breeden-Litzenberger risk-neutral density |
| Time-Series Econometrics | Long memory and leverage diagnostics, GARCH family by MLE, Diebold-Mariano |
| Capital Market Theory | Volatility targeting, mean-variance utility gains, variance risk premium and returns |

## Phase A: decision log (item 4)
- **Step 1:** record the version 1 choices in `docs/decisions.md` with reasons confirmed by the owner,
  flagging those fixed after seeing results (delta cutoff, forecast cap).
- **Step 2:** gradient boosting: tune it inside the walk-forward, or drop it.

## Phase B: GARCH family (item 2)
- **Step 3:** diagnostics on log realized variance: autocorrelation decay (long memory), persistence,
  leverage (do falls raise volatility more than rises?).
- **Step 4:** GARCH(1,1), GJR-GARCH, EGARCH (and possibly Realized GARCH) by maximum likelihood,
  added to the existing walk-forward and Diebold-Mariano tests against EWMA, HAR-RV and Ridge.

## Phase C: variance risk premium (item 1, item 5)
- **Step 5:** theory: Itô and the P&L of a delta-hedged option, ½ Γ S² (σ²_realized − σ²_implied);
  variance swaps and why implied variance is a strip of out-of-the-money options.
- **Step 6:** 30-day model-free implied variance from the SVI surface, checked against that day's VIX;
  risk-neutral density from SVI (Breeden-Litzenberger).
- **Step 7:** variance risk premium history: VIX² against forecast realized variance, 2009–2026;
  its size, sign, crises, and whether it predicts returns.

## Phase D: economic value (item 3)
- **Step 8:** volatility targeting with each forecast (Moreira and Muir, 2017): Sharpe ratios and the
  utility gain of a mean-variance investor, rules frozen before running.

## Phase E: presentation
- **Step 9:** README, notebook, figures, interview-prep addendum; merge `upgrade-v2` and push only
  with the owner's go-ahead.

## Ready for the first session
- Version 1 is on `master` (pushed). This work is on the local branch `upgrade-v2`.
- Data available: SPY/QQQ/IWM/XLF/XLK OHLC since 2005 (cached), SPY option snapshot of
  17 Dec 2026 (cached), VIX since 2005, VIX3M since 2006, VIX9D since 2011 (Yahoo Finance; not cached yet).
- Library available: `arch` 9.0 installs on Python 3.15 (GARCH estimation), if chosen over a hand-written
  maximum likelihood.
- Tests: 3 of 5 test files pass. **Blocker (20 Dec 2026):** Windows Application Control now blocks a
  scikit-learn DLL (`_datasets_pair`) in every project environment, so `test_vol_forecast.py` and
  `test_plots.py` cannot import. The file was not changed (installed 17 Dec); this is a Windows security
  policy (likely Smart App Control), not a code problem. To resolve on the owner's machine first.

## Decisions waiting for the owner (in order)
1. Version 1 log: confirm or correct the reasons for each existing choice (Step 1).
2. Gradient boosting: tune or drop (Step 2).
3. GARCH: which variants; normal or Student-t errors; estimate with `arch` or write the likelihood
   yourself; same 1,000-day window and 21-day refits as the other models, or not (Steps 3–4).
4. Implied variance: VIX itself, or your own SVI-based measure; which horizon (Steps 6–7).
5. Volatility targeting: target level, leverage cap, rebalancing frequency, costs, success criterion (Step 8).
