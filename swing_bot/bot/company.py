"""The information strategy: what analysts, reports and option prices say about a company, not its chart.

Nine signals, every one with the same weight and nothing learned. In the tests (PROTOCOL.md, second
protocol) this simple average did better than every version that learned its weights:

    rank      Zacks rank, from Strong Sell to Strong Buy
    rev4      change of the profit forecast in 4 weeks, relative to the price
    rev12     the same in 12 weeks
    recent    the newest forecast against the average forecast
    sales12   change of the sales forecast in 12 weeks
    surprise  profit in the last report against the forecast (12 weeks)
    reaction  move of the stock around the last report, compared with SPY (12 weeks)
    soon      a report is expected within 4 weeks, by last year's date
    cheapvol  options that expect less volatility than there has been

A missing value counts as average. As in the dynamic strategy, what whole groups of stocks share is removed.
Data: DoltHub, post-no-preference. Every row is used only from the day after its date. The tables are for
personal use, so they are never written to this repository.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from .dynamic import BARS, MIN_STOCKS, TOP, Market, _clean, _rank
from .us_calendar import decision_session
from .zacks import query

SIGNALS = ("rank", "rev4", "rev12", "recent", "sales12", "surprise", "reaction", "soon", "cheapvol")
RANK = "case `rank` when 'Strong Buy' then 2 when 'Buy' then 1 when 'Hold' then 0 when 'Sell' then -1 when 'Strong Sell' then -2 end"
FRESH_DAYS = 9            # an older snapshot is not used
REPORT_WEEKS = 12         # weekly decisions that still count a report
MIN_ROWS = 2000           # a shorter ranking list is a partial upload


@dataclass
class Facts:
    """Everything published before one decision."""
    rank: dict[str, int]
    years: dict[int, pd.DataFrame]              # weeks back (0, 4, 12) -> symbol, end, consensus, recent
    sales: dict[int, pd.DataFrame]              # weeks back (0, 12) -> symbol, end, consensus
    quarters: dict[pd.Timestamp, dict]          # snapshot -> {symbol: end of the quarter that is reported next}
    results: dict[tuple, float] = field(default_factory=dict)      # (symbol, end of quarter) -> reported minus forecast
    options: dict[str, float] = field(default_factory=dict)        # symbol -> implied / realized volatility
    day: pd.Timestamp | None = None             # date of the ranking list
    years_day: dict[int, pd.Timestamp] = field(default_factory=dict)


def newest(days, before) -> pd.Timestamp | None:
    """The last snapshot dated before `before`, unless it is too old."""
    before = pd.Timestamp(before)
    ok = [d for d in days if d < before and (before - d).days <= FRESH_DAYS]
    return max(ok) if ok else None


# ---------------------------------------------------------------------- download
def _packed(sql_columns: str, table: str, where: str, db: str = "earnings") -> list[list]:
    """All rows of a query in one answer; the API returns at most 1000 ordinary rows."""
    rows = query(f"select json_arrayagg(json_array({sql_columns})) x from {table} where {where}", db)
    return json.loads(rows[0]["x"]) if rows and rows[0].get("x") else []


def _published(table: str, start, end, db: str = "earnings") -> list[pd.Timestamp]:
    """Dates in [start, end) on which `table` has rows. Looking up a few large stocks is much faster than scanning the dates."""
    days = ",".join(f"'{d.date()}'" for d in pd.date_range(start, end, inclusive="left"))
    return sorted(pd.Timestamp(r["date"]) for r in query(f"select distinct date from {table} where act_symbol in ('AAPL','JPM','XOM') and date in ({days})", db))


def _frame(rows: list[list], columns: list[str]) -> pd.DataFrame:
    f = pd.DataFrame(rows, columns=columns)
    f["end"] = pd.to_datetime(f["end"], errors="coerce")
    for c in columns[2:]:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    return f.dropna(subset=["end", "consensus"])


def download(session) -> Facts | None:
    """The published facts for the decision at the close of `session`; None without a fresh ranking list."""
    t = pd.Timestamp(session)
    recent = _published("rank_score", t - timedelta(weeks=REPORT_WEEKS + 3), t)
    today = newest(recent, t)
    if today is None:
        return None
    year_ago = _published("rank_score", t - timedelta(weeks=54), t - timedelta(weeks=47) + timedelta(days=1))
    back = {w: newest(recent, t - timedelta(weeks=w)) for w in (0, 4, 12)}
    fiscal = "period in ('Current Year','Next Year')"

    def years(w):
        return _frame(_packed("act_symbol,period_end_date,consensus,recent", "eps_estimate", f"date='{back[w].date()}' and {fiscal}"), ["symbol", "end", "consensus", "recent"])

    def sales(w):
        return _frame(_packed("act_symbol,period_end_date,consensus", "sales_estimate", f"date='{back[w].date()}' and {fiscal}"), ["symbol", "end", "consensus"])

    def quarter(d):
        rows = _packed("act_symbol,period_end_date", "eps_estimate", f"date='{d.date()}' and period='Current Quarter' and consensus is not null")
        return d, {s: pd.Timestamp(e) for s, e in rows if e}

    rank = {s: int(r) for s, r in _packed(f"act_symbol,{RANK}", "rank_score", f"date='{today.date()}'") if r is not None}
    y = {w: years(w) for w, d in back.items() if d is not None}
    s = {w: sales(w) for w, d in back.items() if d is not None and w != 4}
    with ThreadPoolExecutor(3) as pool:
        quarters = dict(pool.map(quarter, recent + year_ago))
    results = {(a, pd.Timestamp(e)): float(r) - float(f) for a, e, r, f in _packed(
        "act_symbol,period_end_date,reported,estimate", "eps_history", f"period_end_date>='{(t - timedelta(days=330)).date()}'") if r is not None and f is not None}
    options, days = {}, _published("volatility_history", t - timedelta(days=FRESH_DAYS), t, "options")
    if days:
        rows = _packed("act_symbol,hv_current,iv_current", "volatility_history", f"date='{days[-1].date()}'", "options")
        options = {a: float(iv) / float(hv) for a, hv, iv in rows if hv and iv and float(hv) > 0 and float(iv) > 0}
    if len(rank) < MIN_ROWS or y[0].empty or 0 not in s or s[0].empty or not quarters[today]:
        return None
    return Facts(rank, y, s, quarters, results, options, today, {w: d for w, d in back.items() if d is not None})


# ---------------------------------------------------------------------- signals
def reports(quarters: dict[pd.Timestamp, dict]) -> list[tuple]:
    """(symbol, snapshot before, first snapshot after, end of the reported quarter): once a company has reported,
    the table moves on to its next quarter."""
    out, last = [], {}
    for d in sorted(quarters):
        for s, end in quarters[d].items():
            if s in last:
                before, old = last[s]
                if 60 <= (end - old).days <= 200 and (d - before).days <= 21:
                    out.append((s, before, d, old))
            last[s] = (d, end)
    return out


def _decisions_since(day: pd.Timestamp, today: pd.Timestamp) -> int:
    """Weekly decisions after `day`, up to and including the one at `today`."""
    n, d = 0, today
    while d > day:
        n += 1
        d = pd.Timestamp(decision_session((d - timedelta(days=7)).date()))
    return n


def measure(market: Market, t: int, facts: Facts, who: np.ndarray, splits: np.ndarray | None = None) -> np.ndarray:
    """[stock x signal] as published, NaN where nothing is known."""
    today, names = market.sessions[t], market.symbols[who]
    price = pd.Series(market.quoted[t, who], index=names)
    x = pd.DataFrame(np.nan, index=names, columns=list(SIGNALS))
    x["rank"] = pd.Series(facts.rank, dtype=float).reindex(names)

    now = facts.years[0]
    x["recent"] = (now["recent"] - now["consensus"]).groupby(now["symbol"]).mean().reindex(names) / price
    for w, name in ((4, "rev4"), (12, "rev12")):
        if w in facts.years:
            both = now.merge(facts.years[w], on=["symbol", "end"], suffixes=("", "_old"))
            change = (both["consensus"] - both["consensus_old"]).groupby(both["symbol"]).mean().reindex(names) / price
            if splits is not None:                # forecasts per share jump at a split
                a = max(0, market.row(facts.years_day[w] - timedelta(days=10)))
                change[(np.nan_to_num(splits[a : t + 1][:, who], nan=1.0) != 1).any(0)] = np.nan
            x[name] = change
    if 0 in facts.sales and 12 in facts.sales:
        both = facts.sales[0].merge(facts.sales[12], on=["symbol", "end"], suffixes=("", "_old"))
        both = both[(both["consensus"] > 0) & (both["consensus_old"] > 0)]
        x["sales12"] = (both["consensus"] / both["consensus_old"] - 1).groupby(both["symbol"]).mean().reindex(names)

    column = {s: i for s, i in zip(names, who)}
    soon = set()
    for s, before, after, end in reports(facts.quarters):
        if s not in column:
            continue
        if timedelta(weeks=47) <= today - after < timedelta(weeks=51, days=1):
            soon.add(s)
        a, b = market.row(before), market.row(after)
        if after < today and a >= 0 and today - after <= timedelta(weeks=REPORT_WEEKS + 1) and _decisions_since(after, today) <= REPORT_WEEKS:
            i = column[s]
            x.loc[s, "reaction"] = (market.last[b, i] / market.last[a, i] - 1) - (market.spy[b] / market.spy[a] - 1)
            x.loc[s, "surprise"] = facts.results.get((s, end), np.nan) / price[s]
    x["soon"] = [float(s in soon) for s in names]
    x["cheapvol"] = -np.log(pd.Series(facts.options, dtype=float).reindex(names))
    return x.to_numpy(dtype=float)


def universe(market: Market, t: int, rank: dict) -> np.ndarray:
    """Columns of the most traded stocks among those that have a rank."""
    ok = market.traded[t] & (market.quoted[t] >= market.min_price) & (market.traded[: t + 1].sum(0) >= BARS) & np.isin(market.symbols, list(rank))
    ok = np.flatnonzero(ok)
    size = np.array([np.median(market.volume[: t + 1, i][market.traded[: t + 1, i]][-20:]) for i in ok])
    return ok[pd.Series(size).rank(ascending=False).to_numpy() <= TOP] if len(ok) else ok


def parts(market: Market, session, facts: Facts | None, splits: np.ndarray | None = None) -> pd.DataFrame:
    """[stock x signal]: the nine signals as ranks without what groups of stocks share; empty when the information is missing."""
    if facts is None:
        return pd.DataFrame(columns=SIGNALS, dtype=float)
    t = market.row(session)
    who = universe(market, t, facts.rank)
    if t < BARS - 1 or len(who) < MIN_STOCKS:
        return pd.DataFrame(columns=SIGNALS, dtype=float)
    base = market.groups(t, who, market.signals(t, who, set()))
    x = np.nan_to_num(np.column_stack([_rank(v) for v in measure(market, t, facts, who, splits).T]))
    return pd.DataFrame(_clean(x, base), index=market.symbols[who], columns=SIGNALS)


def total(p: pd.DataFrame) -> pd.Series:
    return p.sum(axis=1).sort_values(ascending=False, kind="stable") if len(p) else pd.Series(dtype=float)


def score(market: Market, session, facts: Facts | None, splits: np.ndarray | None = None) -> pd.Series:
    """Score of every stock at the close of `session`, best first; empty when the information is missing."""
    return total(parts(market, session, facts, splits))
