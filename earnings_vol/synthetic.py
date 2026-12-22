"""SYNTHETIC data to test the engine. Its results say nothing about real markets.

`premium` is implied / true earnings move. At 1.0 options are fairly priced, so
an honest backtest must lose money (its trading costs).

With fat_tails=True jumps keep the same variance but are Student-t while prices
stay lognormal. That mispricing alone favours an iron fly, so it is NOT a fair
null; it is included to show how sensitive the result is to jump shape.
Run:  python -m earnings_vol.synthetic
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

from .backtest import run, stats

HISTORY = 8  # quarters of past moves generated before the first tradable event


def _bs(spot, k, tv, call):
    d1 = np.log(spot / k) / tv + tv / 2
    c = spot * norm.cdf(d1) - k * norm.cdf(d1 - tv)
    return c if call else c - spot + k


def _chain(day, ticker, spot, strikes, expiries, sigma, jump, spread):
    rows = []
    for exp in expiries:
        tv = np.sqrt(sigma ** 2 * max((exp - day).days, 0.25) / 365 + jump ** 2)
        for right in "CP":
            mid = _bs(spot, strikes, tv, right == "C")
            half = np.maximum(mid * spread / 2, 0.01)
            for k, m, h in zip(strikes, mid, half):
                rows.append((day, ticker, spot, exp, right, k, max(m - h, 0), m + h, 2000))
    return rows


def generate(premium=1.0, tickers=100, start="2022-01-03", end="2026-12-18",
             spread=0.03, seed=0, fat_tails=False):
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range(start, end)
    quarters = pd.date_range(start, end, freq="QS")
    events, quotes = [], []
    for i in range(tickers):
        name = f"SYN{i:03d}"
        true, sigma = rng.uniform(0.05, 0.12), rng.uniform(0.25, 0.6)

        def jump(vol):
            """Simple return with log-variance vol**2 (zero mean if lognormal)."""
            z = rng.standard_t(4) / np.sqrt(2) if fat_tails else rng.normal()
            return float(np.clip(np.exp(z * vol - vol ** 2 / 2) - 1, -0.6, 0.6))

        for q in range(HISTORY):
            d = pd.Timestamp(start) - pd.DateOffset(months=3 * (HISTORY - q))
            events.append((name, d, "AMC", jump(true)))
        for q in quarters:
            day = sessions[sessions.searchsorted(q + pd.Timedelta(days=int(rng.integers(20, 60))))
                           ] if q + pd.Timedelta(days=60) < sessions[-1] else None
            if day is None:
                continue
            nxt = sessions[sessions.get_loc(day) + 1]
            move = jump(np.sqrt(true ** 2 + sigma ** 2 * (nxt - day).days / 365))
            events.append((name, day, "AMC", move))
            spot = 100.0
            strikes = np.arange(60, 141, 2.5)
            friday = day + pd.Timedelta(days=(4 - day.dayofweek) % 7 or 7)
            exps = [friday, friday + pd.Timedelta(days=28)]
            quotes += _chain(day, name, spot, strikes, exps, sigma, premium * true, spread)
            quotes += _chain(nxt, name, spot * (1 + move), strikes, exps, sigma, 0, spread)
    ev = pd.DataFrame(events, columns=["ticker", "announce_date", "timing", "move"])
    qt = pd.DataFrame(quotes, columns=["date", "ticker", "spot", "expiry", "right",
                                       "strike", "bid", "ask", "volume"])
    return ev, qt, sessions


def _job(args):
    premium, fat, seed = args
    equity, trades, _ = run(*generate(premium, seed=seed, fat_tails=fat))
    return dict(premium=premium, fat_tails=fat, seed=seed, **stats(equity, trades))


if __name__ == "__main__":
    jobs = [(p, f, s) for p, f in ((1.0, False), (1.0, True), (1.15, False), (1.3, False))
            for s in range(4)]
    with ProcessPoolExecutor() as ex:
        df = pd.DataFrame(ex.map(_job, jobs))
    print("SYNTHETIC DATA - engine check only, mean over seeds")
    print(df.drop(columns="seed").groupby(["premium", "fat_tails"]).mean().round(3).T.to_string())
