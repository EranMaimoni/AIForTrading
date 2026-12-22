"""Short earnings-volatility strategy: rules only, no I/O.

Sell an iron fly just before an earnings release when the options price a
larger move than the company has historically delivered; close it one session
later. See STRATEGY.md for the reasoning behind each rule.
"""
from dataclasses import dataclass
from math import erf, floor, log, sqrt
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class Config:
    # Signal
    min_history: int = 8          # past earnings moves needed (two years)
    min_premium: float = 1.20     # implied / historical earnings move
    # Contract selection
    max_front_dte: int = 10       # front expiry: calendar days after entry
    min_back_gap: int = 14        # back expiry at least this long after front
    wing_mult: float = 2.0        # wing distance, in implied earnings sigmas
    # Liquidity
    max_spread: float = 0.10      # ATM straddle bid/ask spread / mid
    max_participation: float = 0.05  # share of the thinnest leg's day volume
    # Costs
    spread_paid: float = 1.0      # 1 = sell at bid, buy at ask; 0 = mid
    commission: float = 0.65      # USD per contract, per leg, per side
    # Risk (fractions of equity, measured on maximum loss)
    risk_per_trade: float = 0.01
    risk_per_day: float = 0.06


@dataclass(frozen=True)
class Fly:
    front: object
    strike: float
    put_wing: float
    call_wing: float
    implied_move: float
    premium_ratio: float


def _cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def straddle_value(spot: float, strike: float, total_vol: float) -> float:
    """Black-Scholes straddle, zero rates; total_vol = sigma * sqrt(T)."""
    if total_vol <= 0:
        return abs(spot - strike)
    d1 = log(spot / strike) / total_vol + total_vol / 2
    d2 = d1 - total_vol
    call = spot * _cdf(d1) - strike * _cdf(d2)
    return 2 * call - spot + strike


def implied_total_vol(price: float, spot: float, strike: float) -> Optional[float]:
    """Invert straddle_value by bisection; None if price has no solution."""
    lo, hi = 0.0, 5.0
    if not straddle_value(spot, strike, lo) < price < straddle_value(spot, strike, hi):
        return None
    for _ in range(50):
        mid = (lo + hi) / 2
        if straddle_value(spot, strike, mid) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def implied_earnings_move(w1: float, t1: float, w2: float, t2: float) -> Optional[float]:
    """One-sigma earnings jump from two expiries that both span the event.

    Total variance is w(T) = sigma^2 * T + jump^2, so two points identify jump.
    """
    var = (w1 * t2 - w2 * t1) / (t2 - t1)
    return sqrt(var) if var > 0 else None


def historical_move(moves: Sequence[float], cfg: Config) -> Optional[float]:
    """RMS of past earnings moves (RMS, not mean, so big gaps count fully)."""
    x = np.asarray(moves, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) >= cfg.min_history else None


def _straddle(chain, strike):
    c, p = chain.get(("C", strike)), chain.get(("P", strike))
    if c is None or p is None or c.bid <= 0 or p.bid <= 0:
        return None
    return c.bid + p.bid, c.ask + p.ask


def select_fly(entry_date, spot, chains, past_moves, cfg: Config):
    """Return (Fly, None) or (None, reason). Uses entry-date information only.

    chains: {expiry: {(right, strike): quote with bid/ask/volume}}
    """
    hist = historical_move(past_moves, cfg)
    if not hist:
        return None, "history"
    dte = {e: (e - entry_date).days for e in chains}
    fronts = [e for e in chains if 1 <= dte[e] <= cfg.max_front_dte]
    if not fronts:
        return None, "no_front_expiry"
    front = min(fronts)
    backs = [e for e in chains if dte[e] >= dte[front] + cfg.min_back_gap]
    if not backs:
        return None, "no_back_expiry"
    back = min(backs)

    total_var = {}
    strikes = {}
    for e in (front, back):
        both = [k for r, k in chains[e] if r == "C" and ("P", k) in chains[e]]
        if not both:
            return None, "no_atm"
        k = strikes[e] = min(both, key=lambda s: abs(s - spot))
        q = _straddle(chains[e], k)
        if q is None:
            return None, "no_atm"
        vol = implied_total_vol(sum(q) / 2, spot, k)
        if vol is None:
            return None, "bad_iv"
        total_var[e] = vol ** 2
        if e == front and (q[1] - q[0]) / (sum(q) / 2) > cfg.max_spread:
            return None, "wide_spread"

    move = implied_earnings_move(total_var[front], dte[front], total_var[back], dte[back])
    if move is None:
        return None, "no_event_vol"
    ratio = move / hist
    if ratio < cfg.min_premium:
        return None, "not_rich"

    k = strikes[front]
    width = cfg.wing_mult * move * spot
    # Closest listed strike at or inside the target width, so risk is never wider.
    puts = [s for r, s in chains[front] if r == "P" and k - width <= s < k]
    calls = [s for r, s in chains[front] if r == "C" and k < s <= k + width]
    if not puts or not calls:
        return None, "no_wings"
    return Fly(front, k, min(puts), max(calls), move, ratio), None


def fly_legs(fly: Fly):
    """(right, strike, side): side is -1 for sold legs and +1 for bought."""
    return [("C", fly.strike, -1), ("P", fly.strike, -1),
            ("C", fly.call_wing, 1), ("P", fly.put_wing, 1)]


def fill(quote, side: int, cfg: Config) -> float:
    mid = (quote.bid + quote.ask) / 2
    return mid + side * cfg.spread_paid * (quote.ask - quote.bid) / 2


def size(max_loss: float, volume: float, equity: float, day_risk_left: float,
         cfg: Config) -> int:
    """Contracts, given maximum loss per contract in USD including costs."""
    if max_loss <= 0:
        return 0
    risk = min(cfg.risk_per_trade * equity, day_risk_left)
    return max(0, floor(min(risk / max_loss, cfg.max_participation * volume)))
