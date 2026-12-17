"""Vectorized Black-Scholes pricing, Greeks and implied volatility.

Conventions
-----------
Pricing uses the forward (Black-76) form, so dividends enter only through F:

    C = e^{-rT} [F N(d1) - K N(d2)],    P = e^{-rT} [K N(-d2) - F N(-d1)]
    d1 = [ln(F/K) + sigma^2 T / 2] / (sigma sqrt(T)),    d2 = d1 - sigma sqrt(T)

T is in years, r is continuously compounded and sigma is annualized. All inputs
broadcast against each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import ndtr

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))


class IVStatus(IntEnum):
    """Outcome of one implied volatility inversion."""

    NEWTON = 0
    BRENT = 1
    ZERO_EXTRINSIC = 2  # price equals intrinsic value: IV is 0
    BELOW_INTRINSIC = 3  # violates the lower arbitrage bound: IV is NaN
    ABOVE_MAXIMUM = 4  # violates the upper arbitrage bound: IV is NaN
    INVALID_INPUT = 5  # non-finite input, or F, K or T not positive: IV is NaN
    NOT_CONVERGED = 6  # no root inside the volatility bracket: IV is NaN


@dataclass(frozen=True)
class IVResult:
    """Implied volatilities with the reason for every value."""

    iv: FloatArray
    status: NDArray[np.int64]

    @property
    def valid(self) -> BoolArray:
        """True where a strictly positive IV was found."""
        return (self.status == IVStatus.NEWTON) | (self.status == IVStatus.BRENT)

    def counts(self) -> dict[str, int]:
        """Number of points per status, omitting empty ones."""
        return {s.name: n for s in IVStatus if (n := int(np.sum(self.status == s)))}


@dataclass(frozen=True)
class Greeks:
    """Spot Greeks. Vega is per 1.00 of vol; theta is per year of calendar time."""

    delta: FloatArray
    gamma: FloatArray
    vega: FloatArray
    theta: FloatArray


def _pdf(x: FloatArray) -> FloatArray:
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def _d1_d2(x: FloatArray, s: FloatArray) -> tuple[FloatArray, FloatArray]:
    """d1 and d2 from x = ln(F/K) and s = sigma sqrt(T), using the s -> 0 limit."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(s > 0, x / s, np.where(x == 0, 0.0, np.sign(x) * np.inf))
    return ratio + 0.5 * s, ratio - 0.5 * s


def _undiscounted(
    F: FloatArray, K: FloatArray, s: FloatArray, is_call: BoolArray
) -> FloatArray:
    d1, d2 = _d1_d2(np.log(F / K), s)
    sign = np.where(is_call, 1.0, -1.0)
    return np.maximum(sign * (F * ndtr(sign * d1) - K * ndtr(sign * d2)), 0.0)


def bs_price(
    F: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    is_call: ArrayLike,
) -> FloatArray:
    """Present value of a European option on forward F.

    sigma = 0 or T = 0 gives discounted intrinsic value.
    """
    F_, K_, T_, r_, v_, c_ = np.broadcast_arrays(F, K, T, r, sigma, is_call)
    if np.any(F_ <= 0) or np.any(K_ <= 0) or np.any(T_ < 0) or np.any(v_ < 0):
        raise ValueError("bs_price requires F > 0, K > 0, T >= 0 and sigma >= 0")
    undiscounted = _undiscounted(
        F_.astype(float), K_.astype(float), v_ * np.sqrt(T_), c_.astype(bool)
    )
    return np.exp(-r_ * T_) * undiscounted


def bs_greeks(
    S: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    sigma: ArrayLike,
    is_call: ArrayLike,
    q: ArrayLike = 0.0,
) -> Greeks:
    """Analytical spot Greeks under F = S e^{(r - q) T}.

    With phi = +1 for calls and -1 for puts:

        delta = phi e^{-qT} N(phi d1)
        gamma = e^{-qT} n(d1) / (S sigma sqrt(T))
        vega  = S e^{-qT} n(d1) sqrt(T)
        theta = -S e^{-qT} n(d1) sigma / (2 sqrt(T))
                - phi r K e^{-rT} N(phi d2) + phi q S e^{-qT} N(phi d1)

    To use a parity-implied forward, pass q = r - ln(F / S) / T.
    """
    S_, K_, T_, r_, v_, c_, q_ = np.broadcast_arrays(S, K, T, r, sigma, is_call, q)
    if np.any(S_ <= 0) or np.any(K_ <= 0) or np.any(T_ <= 0) or np.any(v_ <= 0):
        raise ValueError("bs_greeks requires S, K, T and sigma to be positive")
    phi = np.where(c_.astype(bool), 1.0, -1.0)
    sqrt_t = np.sqrt(T_)
    d1, d2 = _d1_d2(np.log(S_ / K_) + (r_ - q_) * T_, v_ * sqrt_t)
    dq, dr, n1 = np.exp(-q_ * T_), np.exp(-r_ * T_), _pdf(d1)
    return Greeks(
        delta=phi * dq * ndtr(phi * d1),
        gamma=dq * n1 / (S_ * v_ * sqrt_t),
        vega=S_ * dq * n1 * sqrt_t,
        theta=(
            -S_ * dq * n1 * v_ / (2.0 * sqrt_t)
            - phi * r_ * K_ * dr * ndtr(phi * d2)
            + phi * q_ * S_ * dq * ndtr(phi * d1)
        ),
    )


def implied_vol(
    price: ArrayLike,
    F: ArrayLike,
    K: ArrayLike,
    T: ArrayLike,
    r: ArrayLike,
    is_call: ArrayLike,
    *,
    tol: float = 1e-12,
    max_iter: int = 50,
    max_vol: float = 10.0,
) -> IVResult:
    """Invert Black-Scholes by Newton-Raphson, with Brent as the fallback.

    The solver works on extrinsic value, which by parity is the undiscounted price
    of the OTM option at the same strike. It solves for s = sigma sqrt(T), starting
    from the inflection point s0 = sqrt(2 |ln(F/K)|) (Manaster-Koehler), where
    vega peaks and Newton cannot overshoot the root. Points that have not converged
    after `max_iter` steps go to `brentq` on (0, max_vol sqrt(T)].

    Parameters
    ----------
    tol
        Convergence tolerance on s, relative to s. Extrinsic values below
        tol * max(F, K) are indistinguishable from rounding and count as zero.
    """
    arrays = np.broadcast_arrays(price, F, K, T, r, is_call)
    shape = arrays[0].shape
    p, f, k, t, rate = (np.asarray(a, dtype=float).ravel() for a in arrays[:5])
    call = np.asarray(arrays[5], dtype=bool).ravel()

    iv = np.full(p.shape, np.nan)
    status = np.full(p.shape, int(IVStatus.INVALID_INPUT), dtype=np.int64)
    ok = np.isfinite(p) & np.isfinite(f) & np.isfinite(k) & np.isfinite(t)
    ok &= np.isfinite(rate) & (f > 0) & (k > 0) & (t > 0)

    with np.errstate(all="ignore"):
        forward_price = p * np.exp(rate * t)
        intrinsic = np.maximum(np.where(call, f - k, k - f), 0.0)
        extrinsic = forward_price - intrinsic
        # A call is worth at most F and a put at most K, so extrinsic < min(F, K).
        ceiling = np.minimum(f, k)
        noise = tol * np.maximum(f, k)

    below = ok & (extrinsic < -noise)
    zero = ok & (np.abs(extrinsic) <= noise)
    above = ok & (extrinsic >= ceiling)
    status[below] = IVStatus.BELOW_INTRINSIC
    status[zero] = IVStatus.ZERO_EXTRINSIC
    iv[zero] = 0.0
    status[above] = IVStatus.ABOVE_MAXIMUM

    idx = np.flatnonzero(ok & ~below & ~zero & ~above)
    if idx.size:
        fi, ki, target = f[idx], k[idx], extrinsic[idx]
        otm_call = ki >= fi
        x = np.log(fi / ki)
        s_max = max_vol * np.sqrt(t[idx])
        # At the money the inflection point is 0, so use Brenner-Subrahmanyam there.
        s = np.maximum(np.sqrt(2.0 * np.abs(x)), _SQRT_2PI * target / fi)
        s = np.minimum(s, s_max)
        done = np.zeros(idx.size, dtype=bool)
        alive = np.ones(idx.size, dtype=bool)
        for _ in range(max_iter):
            j = np.flatnonzero(alive & ~done)
            if not j.size:
                break
            value = _undiscounted(fi[j], ki[j], s[j], otm_call[j])
            vega = fi[j] * _pdf(_d1_d2(x[j], s[j])[0])
            with np.errstate(all="ignore"):
                proposal = s[j] - (value - target[j]) / vega
            good = np.isfinite(proposal) & (proposal > 0) & (proposal <= s_max[j])
            alive[j[~good]] = False
            g = j[good]
            step = np.abs(proposal[good] - s[g])
            s[g] = proposal[good]
            done[g] = step <= tol * s[g]
        iv[idx[done]] = s[done] / np.sqrt(t[idx[done]])
        status[idx[done]] = IVStatus.NEWTON

        for j in np.flatnonzero(~done):
            root = _brent(fi[j], ki[j], target[j], bool(otm_call[j]), s_max[j])
            if root is None:
                status[idx[j]] = IVStatus.NOT_CONVERGED
            else:
                iv[idx[j]] = root / np.sqrt(t[idx[j]])
                status[idx[j]] = IVStatus.BRENT

    return IVResult(iv=iv.reshape(shape), status=status.reshape(shape))


def _brent(
    F: float, K: float, target: float, is_call: bool, s_max: float
) -> float | None:
    """Root in s of OTM price(s) = target on (0, s_max], or None if not bracketed."""

    def objective(s: float) -> float:
        value = _undiscounted(
            np.asarray(F), np.asarray(K), np.asarray(s), np.asarray(is_call)
        )
        return float(value) - target

    lower = 1e-12
    if objective(lower) > 0 or objective(s_max) < 0:
        return None
    return float(brentq(objective, lower, s_max, xtol=1e-14, rtol=1e-14, maxiter=200))
