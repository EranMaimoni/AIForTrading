"""Event-driven backtest. Run:  python -m earnings_vol.backtest EVENTS QUOTES

events.csv: ticker, announce_date, timing (BMO/AMC), move (signed close-to-close
            reaction, used only as history for LATER events)
quotes.csv: date, ticker, spot, expiry, right (C/P), strike, bid, ask, volume
Quotes are end-of-day snapshots of the complete chain (spot unadjusted).
"""
import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .strategy import Config, fill, fly_legs, select_fly, size

MULT = 100


def add_sessions(events: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Entry = last close before the release; exit = first close after it."""
    unknown = ~events.timing.isin(["BMO", "AMC"])
    if unknown.any():
        raise ValueError(f"{unknown.sum()} events have no BMO/AMC timing")
    ev = events.copy()
    a = pd.DatetimeIndex(ev.announce_date)
    bmo = (ev.timing == "BMO").to_numpy()
    first_after = np.where(bmo, sessions.searchsorted(a, "left"),
                           sessions.searchsorted(a, "right"))
    ok = (first_after > 0) & (first_after < len(sessions))
    idx = np.clip(first_after, 1, len(sessions) - 1)
    ev["entry"] = sessions[idx - 1].where(ok)
    ev["exit"] = sessions[idx].where(ok)
    return ev


def _index_quotes(quotes):
    chains, spots = {}, {}
    for q in quotes.itertuples(index=False):
        key = (q.ticker, q.date)
        chains.setdefault(key, {}).setdefault(q.expiry, {})[(q.right, q.strike)] = q
        spots[key] = q.spot
    return chains, spots


def run(events, quotes, sessions, cfg=Config(), capital=100_000.0):
    """Return (daily equity Series, trades DataFrame, skip-reason Counter)."""
    sessions = pd.DatetimeIndex(sessions).unique().sort_values()
    ev = add_sessions(events, sessions).sort_values(["announce_date", "ticker"])
    chains, spots = _index_quotes(quotes)

    past = defaultdict(list)
    by_entry = defaultdict(list)
    for e in ev.itertuples(index=False):
        if pd.notna(e.entry):
            by_entry[e.entry].append((e, list(past[e.ticker])))
        past[e.ticker].append(e.move)

    equity, trades, skips = capital, [], Counter()
    open_pnl = 0.0  # booked at the next session's close; all trades last one session
    curve = {}
    for day in sessions:
        equity += open_pnl
        open_pnl = 0.0
        curve[day] = equity

        candidates = []
        for e, moves in by_entry.get(day, []):
            chain = chains.get((e.ticker, day))
            if chain is None:
                skips["no_quotes"] += 1
                continue
            fly, why = select_fly(day, spots[e.ticker, day], chain, moves, cfg)
            if fly is None:
                skips[why] += 1
            else:
                candidates.append((fly, e, chain[fly.front]))
        # Richest first when the daily risk budget is short.
        candidates.sort(key=lambda c: -c[0].premium_ratio)
        budget = cfg.risk_per_day * equity
        for fly, e, chain in candidates:
            legs = fly_legs(fly)
            credit = -sum(s * fill(chain[r, k], s, cfg) for r, k, s in legs)
            fees = 2 * len(legs) * cfg.commission
            width = max(fly.strike - fly.put_wing, fly.call_wing - fly.strike)
            max_loss = (width - credit) * MULT + fees
            if credit <= 0 or max_loss <= 0:
                skips["bad_credit"] += 1
                continue
            volume = min(chain[r, k].volume for r, k, _ in legs)
            n = size(max_loss, volume, equity, budget, cfg)
            if n == 0:
                skips["size_zero"] += 1
                continue
            budget -= n * max_loss
            exit_chain = chains.get((e.ticker, e.exit), {}).get(fly.front, {})
            missing = any((r, k) not in exit_chain for r, k, _ in legs)
            if missing:
                pnl = -max_loss  # never drop a trade that cannot be marked
            else:
                debit = -sum(s * fill(exit_chain[r, k], -s, cfg) for r, k, s in legs)
                pnl = (credit - debit) * MULT - fees
            open_pnl += n * pnl
            trades.append(dict(ticker=e.ticker, entry=day, exit=e.exit, contracts=n,
                               premium_ratio=fly.premium_ratio,
                               implied_move=fly.implied_move, move=e.move,
                               credit=credit, max_loss=n * max_loss, pnl=n * pnl,
                               ret=n * pnl / equity, assumed_max_loss=missing))
    return pd.Series(curve, name="equity"), pd.DataFrame(trades), skips


def stats(equity, trades):
    r = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    out = dict(cagr=(equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1,
               sharpe=r.mean() / r.std() * 252 ** 0.5 if r.std() > 0 else float("nan"),
               max_drawdown=(equity / equity.cummax() - 1).min(),
               worst_day=r.min(), trades=len(trades))
    if len(trades):
        out.update(win_rate=(trades.pnl > 0).mean(),
                   avg_pnl_on_risk=(trades.pnl / trades.max_loss).mean(),
                   assumed_max_loss=int(trades.assumed_max_loss.sum()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("events")
    p.add_argument("quotes")
    p.add_argument("--capital", type=float, default=100_000)
    p.add_argument("--out", help="write equity and trades CSVs with this prefix")
    a = p.parse_args()
    events = pd.read_csv(a.events, parse_dates=["announce_date"])
    quotes = pd.read_csv(a.quotes, parse_dates=["date", "expiry"])
    # Needs quotes on every trading day for at least one ticker.
    equity, trades, skips = run(events, quotes, quotes.date.unique(), capital=a.capital)
    for k, v in stats(equity, trades).items():
        print(f"{k:18} {v:.4g}")
    print("skipped:", dict(skips))
    if a.out:
        equity.to_csv(a.out + "_equity.csv", index_label="date")
        trades.to_csv(a.out + "_trades.csv", index=False)


if __name__ == "__main__":
    main()
