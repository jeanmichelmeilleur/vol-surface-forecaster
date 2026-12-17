# Project: Arbitrage-Free SVI Volatility Surface & Realized Volatility Forecaster

## Goal
Build a production-clean, reproducible Python repository that:
1. Ingests option chain data (SPY / SPX or Canadian ETF equivalents via `yfinance` with local caching), cleans noisy/stale quotes, and builds a composite OTM smile.
2. Inverts Black-Scholes for implied volatilities and fits a smooth **Raw SVI** volatility surface per expiry with explicit **butterfly** and **calendar no-arbitrage checks**.
3. Benchmarks classical realized volatility forecasters (**EWMA, HAR-RV / GARCH**) against a pooled ML model (**Ridge / Gradient Boosting or MLP**) using **strict walk-forward validation** inspired by Zhang, Zhang, Cucuringu, & Qian (*Volatility Forecasting with Machine Learning and Intraday Commonality*, JFEC / Oxford-Man Institute).

## Non-Negotiable Financial & Numerical Rules
- **OTM Composite Smile Only:** For each expiry, use **puts** for $K < F$ and **calls** for $K \ge F$, where $F$ is the forward price implied via **put-call parity** ($F = K + e^{rT}(C - P)$ averaged over liquid near-ATM strikes)—never blindly substitute spot $S$ for $F$.
- **Stale Quote Filtering:** Filter out `bid <= 0`, wide spreads (`(ask - bid) / mid > 0.50`), and low open interest (`OI < 10`) before calibration. Log how many contracts are dropped at each filter stage.
- **IV Solver Robustness:** Implement vectorized Black-Scholes inversion using **Newton-Raphson** with a **Brent (`scipy.optimize.brentq`) fallback** bounded inside arbitrage limits. Handle edge cases (zero extrinsic value, tiny $T$) gracefully without NaN pollution.
- **No-Arbitrage Constraints:**
  - **Raw SVI parameterization:** $w(k) = a + b \left(\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right)$, where $k = \ln(K / F)$ and $w(k) = \sigma_{\text{IV}}^2 T$.
  - **Butterfly check:** Ensure non-negative risk-neutral density $g(k) \ge 0$ across a dense strike grid (and report the exact parameter bounds: $b \ge 0$, $|\rho| < 1$, $\sigma > 0$, $a + b\sigma\sqrt{1-\rho^2} \ge 0$, and Lee moment bound $b(1 + |\rho|) \le 2$; the looser $\le 4$ is reported for reference only, since in total variance $g(k) \to 1/4 - s^2/16$ for wing slope $s$, which is negative once $s > 2$).
  - **Calendar check:** Total variance must be non-decreasing across expiries at fixed log-moneyness $k$: $w(k, T_{i}) \ge w(k, T_{i-1})$.
- **No Lookahead Bias:** All volatility forecasting models must use expanding or rolling **walk-forward out-of-sample splits**. Fit scalers and parameters strictly on past data.

## Engineering Standards
- Python 3.11+, strict type hints, docstrings explaining math conventions.
- Use `pytest` for all tests. Every numerical module must have unit tests verifying mathematical invariants.
- Keep functions modular and vectorized with NumPy where possible. Never dump everything into one giant notebook.
- Always run `pytest` after writing or modifying a module to verify it passes.

## Conventions
- `T` is in years (ACT/365, expiry at 16:00 New York). Rates are continuously compounded. Vega is per 1.00 of vol, theta per year.
- Modules are imported as `from src.<module> import ...`, run from the repository root.
- Filter order: liquidity filters, then the parity forward (needs both calls and puts), then the OTM filter, then implied vols, then the |delta| >= 0.05 trim.
- SVI slices are fitted shortest expiry first, each penalized for falling below the previous one in total variance.

## Commands (Windows)
- Set up: `python -m venv .venv`, then `.venv\Scripts\python -m pip install -e ".[dev,notebook]"`
- Test: `.venv\Scripts\python -m pytest`
