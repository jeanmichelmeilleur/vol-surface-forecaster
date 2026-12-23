# Version 2 plan: one volatility project, tied to the MSc courses

Version 1 has two separate halves: an implied volatility surface (one day) and realized
volatility forecasts (history). Version 2 connects them through the variance risk premium,
adds the GARCH family, and judges forecasts by the portfolio decisions they drive.
Every modelling choice is made by the project owner and logged in `docs/decisions.md`;
evaluation rules were frozen by committing them to the decision log before each result was computed.

| Course | Where it appears |
|---|---|
| Futures & Options | Surface, delta-hedged option P&L, variance swaps, model-free implied variance |
| Mathematics for FE | Itô and the hedging-error formula, Breeden-Litzenberger risk-neutral density |
| Time-Series Econometrics | Long memory and leverage diagnostics, GARCH family by MLE, Diebold-Mariano |
| Capital Market Theory | Volatility targeting, alpha and Sharpe-ratio tests, variance risk premium |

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
- **Step 9:** README, notebook, figures; merge `upgrade-v2` and push only with the owner's go-ahead.

## Status (23 Dec 2026)
- **Phases A-E done** on the local branch `upgrade-v2`; decisions 1-36 and every result are in
  `docs/decisions.md`.
- `scripts/run_v2.py` reproduces every logged number (verified 22 Dec 2026);
  `scripts/make_figures.py` builds the figures. 151 tests pass.
- VIX3M and VIX9D were not needed: the 30-day VIX matched the 21-day horizon chosen.
- Remaining: push to GitHub, only with the owner's go-ahead.
