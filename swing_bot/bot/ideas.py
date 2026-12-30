"""Twenty more strategies for the league, every one a different idea (protocol 25).

Two kinds. A plan names the funds that should be held from the next open. A score ranks stocks, best first.
The research simulation (research/ideas_rounds.py) runs these same functions day by day.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .us_calendar import next_session

GOODS = ("GLD", "SLV", "USO", "UNG", "CPER", "DBA")
COUNTRIES = ("EWJ", "EWG", "EWU", "EWC", "EWA", "EWZ", "EWW", "EWY", "EWT", "INDA", "FXI", "EIS", "EZA", "TUR", "EWP", "EWI", "EWQ", "EWL", "EWS", "THD")
FUNDS = ("SSO", "IEF", "TLT", "HYG") + GOODS + COUNTRIES
VIX = "^VIX"
YEARS_BACK = 5                       # history of the funds and of the same month in earlier years
# Days of the scheduled interest rate decisions. The 2027 list was changed on 2026-11-12: there is no decision in October.
FOMC = tuple(date.fromisoformat(x) for x in """
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
2027-01-27 2027-03-17 2027-04-28 2027-06-09 2027-07-28 2027-09-15 2027-11-17 2028-01-26""".split())

# name: (slots, stop, target, trail, longest holding), decided every day?
MEDIUM, LONG = (10, 5, 10, 5, 60), (10, 5, 0, 5, 252)
PLANS = {"turn": ((1, 0, 0, 0, 0), True), "summer": ((1, 0, 0, 0, 0), True), "fomc": ((1, 0, 0, 0, 0), True), "fear": ((1, 0, 0, 0, 0), True),
         "credit": ((1, 0, 0, 0, 0), False), "mix": ((3, 0, 0, 0, 0), False), "goods": ((3, 0, 0, 0, 0), False), "countries": ((3, 0, 0, 0, 252), False)}
SCORES = {"switch": MEDIUM, "buyback": LONG, "turnaround": LONG, "raise": MEDIUM, "payday": (10, 5, 0, 0, 21), "season": (10, 5, 0, 0, 0), "overnight": MEDIUM,
          "gather": MEDIUM, "january": (10, 0, 0, 0, 21), "newcomers": MEDIUM, "giants": (10, 0, 0, 0, 0), "quiet": MEDIUM}
NEEDS_STATEMENTS = ("buyback", "turnaround")
KEEP = {"switch": 200, "buyback": 200, "giants": 15}


# ---------------------------------------------------------------------- plans
def month_place(day: date) -> tuple[int, int]:
    """(number of this session in its month, sessions left after it)."""
    n, k = 0, next_session(date(day.year, day.month, 1) - timedelta(days=1))
    while k < day:
        n, k = n + 1, next_session(k)
    left, k = 0, next_session(day)
    while k.month == day.month:
        left, k = left + 1, next_session(k)
    return n + 1, left


def plan(name: str, c: pd.DataFrame, entry: date, held: set[str]) -> list[str]:
    """The funds to hold from the open of `entry`. `c`: adjusted closes of the funds and SPY, and the VIX, up to the decision."""
    c = c.ffill(limit=5)
    last = c.iloc[-1]
    over = lambda k, n: last[k] > c[k].tail(n).mean()
    ratio = c["HYG"] / c["IEF"]
    credit = ratio.iloc[-1] >= ratio.tail(100).mean()
    rising = lambda k: over(k, 200) and last[k] > c[k].iloc[-64]
    if name == "turn":
        nth, left = month_place(entry)
        return ["SSO"] if (nth <= 3 or left == 0) and over("SPY", 200) and credit else []
    if name == "summer":
        return ["IEF"] if 5 <= entry.month <= 10 and not (over("SPY", 100) and credit) else []
    if name == "fomc":
        return ["SSO"] if "SSO" in held and entry in FOMC or (entry in FOMC or next_session(entry) in FOMC) and last[VIX] >= 15 and over("SPY", 200) else []
    if name == "fear":
        turned = last[VIX] < c[VIX].tail(5).max() and last["SPY"] <= 0.9 * c["SPY"].tail(252).max()
        return ["SSO"] if last[VIX] >= 30 and turned or "SSO" in held and not last[VIX] < 20 else []
    if name == "credit":
        return ["IEF"] if not credit and not over("SPY", 50) else []
    if name == "mix":
        return [k for k in ("GLD", "TLT") if rising(k)]
    if name == "goods":
        g = c[list(GOODS)]
        year = last[list(GOODS)] / g.iloc[-253] - 1
        good = year[(year > 0) & np.array([rising(k) for k in GOODS])]
        return list(good.sort_values(ascending=False).index[:3])
    if name == "countries":
        g = c[list(COUNTRIES)]
        fell = (g.iloc[-1] / g.iloc[-757] - 1).dropna().sort_values()
        return sorted(held) + [k for k in fell.index if k not in held and rising(k)][: 3 - len(held)]
    raise KeyError(name)


# ---------------------------------------------------------------------- stocks
def measure(opened: pd.DataFrame, close: pd.DataFrame, dividend: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    """More columns for the picture of trader.measure. Adjusted open and close, dividends in quoted dollars, 253 sessions."""
    n = 253
    o, c, paid = opened.tail(n), close.tail(n), dividend.tail(n).fillna(0)
    r = np.log(c.ffill()).diff()
    night = np.log(o / c.shift()).tail(63)
    out = pd.DataFrame({"night": night.mean() / night.std(ddof=0), "still": r.tail(10).sum().abs() / (r.tail(63).std(ddof=0) * 10 ** 0.5),
                        "updays": (r > 0).mean() - (r < 0).mean()})
    whole = ~(split.tail(n).fillna(1) != 1).any()                    # after a split the payments are not comparable
    times, v = (paid > 0).sum(), paid.to_numpy()
    place = np.where(v > 0, np.arange(len(v))[:, None], -1)
    newest = place.max(0)
    amount = np.where(newest >= 0, v[newest, np.arange(v.shape[1])], np.nan)
    earlier = np.where(place == newest, 0, v).max(0)
    with np.errstate(all="ignore"):
        up = pd.Series(amount / earlier - 1, index=paid.columns)
    regular = whole & (times >= 3)
    ago = len(v) - 1 - pd.Series(newest, index=paid.columns)
    out["raise"] = up.where(regular & (ago < 63) & up.between(0.03, 0.5))
    out["due"] = regular & (paid.head(22) > 0).any() & (ago >= 40) & (len(v) == n)
    out["paid"] = paid.sum()
    return out.replace([np.inf, -np.inf], np.nan)


def statements(q: pd.DataFrame, today) -> pd.DataFrame:
    """[stock]: change in the number of shares in a year, and the margin of companies that turned from a loss to a profit.
    `q`: symbol, date, period, shares, income, sales. A quarter is known after 75 days, a fiscal year after 105."""
    today, year_end = pd.Timestamp(today), pd.MultiIndex.from_frame(q.loc[q["period"] == "Year", ["symbol", "date"]])
    a = q[q["period"] == "Quarter"].drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"])
    wait = np.where(pd.MultiIndex.from_frame(a[["symbol", "date"]]).isin(year_end), 105, 75)
    a = a[(a["date"] + pd.to_timedelta(wait, unit="D") <= today) & (a["date"] >= today - timedelta(days=900))]
    g = a.groupby("symbol")
    back = g.cumcount(ascending=False)
    at = lambda k, col: a[back == k].set_index("symbol")[col]
    fresh = at(0, "date")
    fresh = fresh[fresh >= today - timedelta(days=230)]
    year = (fresh - at(4, "date").reindex(fresh.index)).dt.days.between(350, 380)
    two = (fresh - at(7, "date").reindex(fresh.index)).dt.days.between(620, 660)
    out = pd.DataFrame(index=fresh.index)
    out["shares"] = (at(0, "shares") / at(4, "shares").where(lambda s: s > 0) - 1).reindex(fresh.index).where(year)
    total = lambda col, k: a[back.between(k, k + 3)].groupby("symbol")[col].sum(min_count=4).reindex(fresh.index)
    now, old, sales = total("income", 0), total("income", 4), total("sales", 0)
    both = (at(0, "income").reindex(fresh.index) > 0) & (at(1, "income").reindex(fresh.index) > 0)
    margin = now / sales.where(sales > 0)
    out["turned"] = margin.where(two & both & (now > 0) & (old <= 0) & (margin <= 0.5))
    return out


def same_month(monthly: pd.DataFrame, month: pd.Period) -> pd.Series:
    """Average gap from the other stocks in the same month of the last years. `monthly`: [month x stock] returns, only months that have ended."""
    old = [month - 12 * k for k in range(1, YEARS_BACK + 1)]
    g = monthly.reindex(old)
    g = g.sub(g.mean(axis=1), axis=0)
    return g.mean().where(g.notna().sum() >= 3)


def score(name: str, x: pd.DataFrame, c: pd.DataFrame, season: pd.Series | None) -> pd.Series:
    """`x`: the 1000 most traded stocks (for newcomers: the young ones), with the columns of measure and statements."""
    from .trader import choose
    if name == "switch":
        spy = c["SPY"].ffill()
        up, calm = spy.iloc[-1] > spy.tail(200).mean(), c[VIX].ffill().iloc[-1] < 20
        s = choose("M3" if calm else "S2", x, None) if up else x["calm"]
    else:
        s = {"buyback": lambda: -x["shares"][x["shares"].between(-0.3, 0, inclusive="left")], "turnaround": lambda: x["turned"], "raise": lambda: x["raise"],
             "payday": lambda: (x["paid"] / x["price"])[x["due"].fillna(False).astype(bool)], "season": lambda: season.reindex(x.head(500).index), "overnight": lambda: x["night"],
             "gather": lambda: x["volume10"][(x["volume10"] >= 1.5) & (x["still"] < 0.5)], "january": lambda: -x["year"][x["year"] <= -0.3],
             "newcomers": lambda: x["quarter"][x["quarter"] > 0], "giants": lambda: x["money"], "quiet": lambda: x["updays"].reindex(x["year"].nlargest(200).index)}[name]()
    return s.dropna().astype(float).sort_values(ascending=False, kind="stable")


# ---------------------------------------------------------------------- the nightly downloads
def download_statements(today: date) -> pd.DataFrame:
    """Quarters and years of the last 28 months, all companies."""
    from .company import _packed
    ends = [d.date() for d in pd.date_range(today - timedelta(days=900), today - timedelta(days=60), freq="ME")]
    get = lambda d: _packed("act_symbol,date,period,average_shares,net_income,sales", "income_statement", f"date='{d}'")
    with ThreadPoolExecutor(3) as pool:
        rows = [r for x in pool.map(get, ends) for r in x]
    q = pd.DataFrame(rows, columns=["symbol", "date", "period", "shares", "income", "sales"])
    q["date"] = pd.to_datetime(q["date"].str[:10])
    for k in ("shares", "income", "sales"):
        q[k] = pd.to_numeric(q[k], errors="coerce")
    return q


def download_season(symbols: list[str], entry: date, folder: Path, write: bool) -> pd.Series:
    """same_month for the month of `entry`, kept in season.json so that it is downloaded once a month."""
    from .prices import fetch
    month, path = pd.Period(entry, "M"), folder / "season.json"
    if path.exists():
        s = json.loads(path.read_text())
        if s["month"] == str(month):
            return pd.Series(s["score"], dtype=float)

    def one(k):
        try:
            b = fetch(k, str((month - 12 * YEARS_BACK - 1).start_time.date()), str(entry))
        except ConnectionError:
            return k, None
        return k, None if b is None else (b["close"] * b["factor"]).groupby(b.index.to_period("M")).last()

    with ThreadPoolExecutor(8) as pool:
        m = pd.DataFrame({k: s for k, s in pool.map(one, symbols) if s is not None}).sort_index()
    out = same_month(m.pct_change(fill_method=None), month).dropna()
    if write and len(out) > 200:
        path.write_text(json.dumps({"month": str(month), "score": {k: round(float(v), 5) for k, v in out.items()}}, separators=(",", ":")))
    return out
