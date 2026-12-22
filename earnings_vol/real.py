"""Backtest on DoltHub post-no-preference/options end-of-day quotes.

Run:  python -m earnings_vol.real DATA_DIR
DATA_DIR holds events.csv, moves.csv, entry.csv.gz, exit.csv.gz (see REAL_DATA.md).

Differences from backtest.py, all forced by the data:
* snapshots exist on 2-5 days a week, so exit is the first one after the release;
* the nearest expiry is about two weeks out (front DTE limit raised to 25);
* no volume, so the participation cap cannot be applied;
* strikes can be absent at exit. Those legs are priced from the neighbouring
  implied vols. Dropping such trades would hide exactly the largest gaps.
"""
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .strategy import Config, fill, fly_legs, implied_total_vol, select_fly, straddle_value

BASE = Config(max_front_dte=25)
CAPITAL = 100_000.0


def option_value(right, spot, strike, tv):
    s = straddle_value(spot, strike, tv)
    return (s + spot - strike) / 2 if right == "C" else (s - spot + strike) / 2


def load_chains(path):
    df = pd.read_csv(path, parse_dates=["date", "expiration"])
    out = defaultdict(lambda: defaultdict(dict))
    for q in df.itertuples(index=False):
        out[q.act_symbol, q.date][q.expiration][q.call_put[0], float(q.strike)] = (
            SimpleNamespace(bid=float(q.bid), ask=float(q.ask), volume=float("inf")))
    return out


def parity_spot(chain):
    """Forward from put-call parity at the strike where call and put mids meet."""
    best = None
    for (r, k), c in chain.items():
        p = chain.get(("P", k)) if r == "C" else None
        if p is None or c.ask <= 0 or p.ask <= 0:
            continue
        diff = (c.bid + c.ask - p.bid - p.ask) / 2
        if best is None or abs(diff) < abs(best[0]):
            best = diff, k
    return None if best is None else best[1] + best[0]


def smile(chain, spot, years):
    """Sorted (log-moneyness, annual vol, half spread) from out-of-the-money quotes."""
    pts = []
    for (r, k), q in chain.items():
        if q.bid <= 0 or (r == "C") != (k >= spot):
            continue
        mid = (q.bid + q.ask) / 2
        straddle = 2 * mid + (spot - k if r == "P" else k - spot)
        tv = implied_total_vol(straddle, spot, k)
        if tv:
            pts.append((np.log(k / spot), tv / sqrt(years), (q.ask - q.bid) / 2))
    return sorted(pts)


def exit_quote(chains, expiry, day, right, strike, spot):
    """Listed quote if present, otherwise a model quote from the nearest smile."""
    q = chains.get(expiry, {}).get((right, strike))
    if q is not None and q.ask > 0:
        return q, False
    source = min(chains, key=lambda e: abs((e - expiry).days))
    pts = smile(chains[source], spot, max((source - day).days, 1) / 365)
    if len(pts) < 3:
        return None, True
    x, vol, half = map(np.array, zip(*pts))
    m = np.log(strike / spot)
    tv = np.interp(m, x, vol) * sqrt(max((expiry - day).days, 1) / 365)
    value, h = option_value(right, spot, strike, tv), np.interp(m, x, half)
    return SimpleNamespace(bid=max(value - h, 0), ask=value + h), True


def candidates(events, moves, entry, exit_, cfg):
    """One row per qualifying event with per-contract economics."""
    hist = {s: g.sort_values("ann") for s, g in moves.groupby("sym")}
    rows, skips = [], Counter()
    for e in events.itertuples(index=False):
        ch, xch = entry.get((e.sym, e.entry)), exit_.get((e.sym, e.exit))
        if not ch:
            skips["no_entry_quotes"] += 1
            continue
        g = hist.get(e.sym)
        past = [] if g is None else g.move[g.ann < e.ann].tolist()
        spot = parity_spot(ch[min(ch)])
        if spot is None:
            skips["no_spot"] += 1
            continue
        fly, why = select_fly(e.entry, spot, ch, past, cfg)
        if fly is None:
            skips[why] += 1
            continue
        legs = fly_legs(fly)
        credit = -sum(s * fill(ch[fly.front][r, k], s, cfg) for r, k, s in legs)
        fees = 2 * len(legs) * cfg.commission
        width = max(fly.strike - fly.put_wing, fly.call_wing - fly.strike)
        risk = (width - credit) * 100 + fees
        if credit <= 0 or risk <= 0:
            skips["bad_credit"] += 1
            continue
        xspot = parity_spot(xch[min(xch)]) if xch else None
        pnl, modelled = -risk, None
        if xspot:
            qs = [exit_quote(xch, fly.front, e.exit, r, k, xspot) for r, k, _ in legs]
            if all(q for q, _ in qs):
                debit = -sum(s * fill(q, -s, cfg) for (q, _), (_, _, s) in zip(qs, legs))
                pnl = (credit - debit) * 100 - fees
                modelled = sum(m for _, m in qs)
        rows.append(dict(sym=e.sym, entry=e.entry, exit=e.exit, ratio=fly.premium_ratio,
                         implied=fly.implied_move, spot=spot,
                         move=xspot / spot - 1 if xspot else np.nan,
                         credit=credit, risk=risk, pnl=pnl, r=pnl / risk,
                         modelled_legs=modelled))
    return pd.DataFrame(rows), skips


def portfolio(c, days, cfg, capital=CAPITAL):
    equity, booked, curve, n = capital, defaultdict(float), {}, 0
    by_day = {d: g.sort_values("ratio", ascending=False) for d, g in c.groupby("entry")}
    for d in days:
        equity += booked.pop(d, 0.0)
        curve[d] = equity
        budget = cfg.risk_per_day * equity
        for t in by_day.get(d, pd.DataFrame()).itertuples():
            k = int(min(cfg.risk_per_trade * equity, budget) // t.risk)
            if k > 0:
                budget -= k * t.risk
                booked[t.exit] += k * t.pnl
                n += 1
    return pd.Series(curve), n


def bootstrap_ci(c, reps=4000, seed=0):
    """95% interval for mean return on risk, resampling entry dates as blocks."""
    g = c.groupby("entry").r.agg(["sum", "count"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (reps, len(g)))
    s = g[i].sum(axis=1)
    return np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])


def summary(c, days, cfg):
    eq, n = portfolio(c, days, cfg)
    r = eq.pct_change().dropna()
    lo, hi = bootstrap_ci(c)
    yrs = (days[-1] - days[0]).days / 365.25
    return dict(events=len(c), traded=n, win=(c.pnl > 0).mean(), mean_r=c.r.mean(),
                ci_lo=lo, ci_hi=hi, cagr=(eq.iloc[-1] / CAPITAL) ** (1 / yrs) - 1,
                sharpe=r.mean() / r.std() * sqrt(252) if r.std() else np.nan,
                maxdd=(eq / eq.cummax() - 1).min()), eq


def main(d):
    ev = pd.read_csv(f"{d}/events.csv", parse_dates=["ann", "entry", "exit"])
    mv = pd.read_csv(f"{d}/moves.csv", parse_dates=["ann"])
    entry, exit_ = load_chains(f"{d}/entry.csv.gz"), load_chains(f"{d}/exit.csv.gz")
    days = pd.bdate_range("2022-01-03", "2026-12-18")
    runs = {"BASE (rules as written)": BASE,
            "no filter (every event)": replace(BASE, min_premium=0),
            "premium >= 1.1": replace(BASE, min_premium=1.1),
            "premium >= 1.3": replace(BASE, min_premium=1.3),
            "half the spread": replace(BASE, spread_paid=0.5),
            "mid price (unrealistic)": replace(BASE, spread_paid=0.0)}
    table = {}
    for name, cfg in runs.items():
        c, skips = candidates(ev, mv, entry, exit_, cfg)
        table[name], eq = summary(c, days, cfg)
        if cfg is BASE:
            c.to_csv(f"{d}/trades.csv", index=False)
            eq.to_csv(f"{d}/equity.csv")
            print("skipped:", dict(skips))
            print("exit unmarkable (booked at max loss):", int(c.modelled_legs.isna().sum()),
                  "| trades with a modelled leg:", int((c.modelled_legs > 0).sum()))
            print(c.groupby(c.entry.dt.year).r.agg(["count", "mean", "min"]).round(3))
    print(pd.DataFrame(table).T.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
