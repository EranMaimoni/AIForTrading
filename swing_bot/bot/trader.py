"""Paper book "trader": short, medium and long trades side by side, every one of them closed sooner or later (protocol 20).

    python -m bot.trader run        after the New York close: replay the sessions since the last run, decide for the next open
    python -m bot.trader look       the same picture and candidates, nothing is written
    python -m bot.trader report     rewrite the report from the ledger

Three sleeves with their own money, slots and exits (SLEEVES). Idle money sits in SPY, so the difference from SPY comes
only from the trades. The research simulation (research/trader_rounds.py) runs these same functions day by day.
Nothing is ever sent to a broker.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .broker import Book, Order, Rules
from .indicators import cost_per_side, wilder

CAPITAL, COMMISSION, SPY_COST = 10_000.0, 1.0, 0.0002
TIERS = [(200e6, 0.0005), (50e6, 0.001), (20e6, 0.0015), (0, 0.0025)]
MIN_PRICE, BARS, KEEP, POOL = 5.0, 253, 200, 50
SLEEVES = {
    "short": {"label": "קצרות", "share": 0.2, "pick": "S1", "top": 500, "daily": True, "rules": Rules(3, 3, 3, 0, 10, COMMISSION)},
    "medium": {"label": "בינוניות", "share": 0.3, "pick": "M1", "top": 1000, "daily": False, "rules": Rules(5, 5, 10, 5, 60, COMMISSION)},
    "long": {"label": "ארוכות", "share": 0.5, "pick": "L1", "top": 1000, "daily": False, "rules": Rules(7, 5, 0, 5, 252, COMMISSION)},
}


@dataclass
class Sleeve(Book):
    """A book whose idle cash is invested in SPY: sold and bought at the open, together with the trades."""

    def session(self, day: str, bar_of, spy: dict) -> list[dict]:
        """`spy`: overnight (last close to open, with the dividend) and intraday growth."""
        self.cash *= spy["overnight"]
        self._idle, self._spy = self.cash, spy
        return self.process(day, bar_of)

    def _corporate_actions(self, p, bar) -> None:
        before = self.cash
        super()._corporate_actions(p, bar)
        self._idle += self.cash - before              # a dividend is swept without a separate order

    def _opened(self) -> None:
        moved = abs(self.cash - self._idle)
        if moved > 1:
            self.cash = max(0.0, self.cash - moved * SPY_COST - COMMISSION)
        self.cash *= self._spy["intraday"]


def new_books() -> dict[str, Sleeve]:
    return {k: Sleeve(k, CAPITAL * s["share"], s["rules"]) for k, s in SLEEVES.items()}


# ---------------------------------------------------------------------- what is measured
def measure(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """One row per stock at the last close. Adjusted prices, dollar volume, BARS sessions or more."""
    close, high, low, volume = (x.tail(BARS) for x in (close, high, low, volume))
    c = close.ffill()
    last, change = c.iloc[-1], c.diff()
    r = np.log(c).diff()
    vol = r.tail(63).std(ddof=0)
    up, down = change.clip(lower=0).tail(60), (-change.clip(upper=0)).tail(60)
    gain, loss = (x.ewm(alpha=0.5, adjust=False).mean().iloc[-1] for x in (up, down))
    prev = c.shift(1)
    true_range = (np.maximum(high, prev) - np.minimum(low, prev)).where(close.notna())
    mean200 = c.tail(200).mean()
    out = pd.DataFrame({
        "price": last, "traded": close.iloc[-1].notna(), "bars": close.notna().sum(),
        "atr": wilder(true_range.tail(120), 14).ffill().iloc[-1], "money": volume.tail(20).median(),
        "above200": last > mean200, "rsi2": 100 * gain / (gain + loss).where(gain + loss > 0),
        "week": r.tail(5).sum() / (vol * 5 ** 0.5), "quarter": r.tail(63).sum() / (vol * 63 ** 0.5),
        "day": last / c.iloc[-2] - 1, "top20": last >= c.tail(20).max(), "top60": last >= c.tail(60).max(),
        "volume1": volume.iloc[-1] / volume.iloc[-21:-1].mean(), "volume10": volume.tail(10).mean() / volume.iloc[-130:-10].mean(),
        "year": c.iloc[-22] / c.iloc[0] - 1, "over200": last / mean200, "peak": last / c.max(),
    })
    return out.replace([np.inf, -np.inf], np.nan)


def rank(x: pd.Series) -> pd.Series:
    return x.rank(pct=True) - 0.5


def choose(name: str, x: pd.DataFrame, company: pd.Series | None) -> pd.Series:
    """Score of the stocks that pass the rule, best first."""
    if name in ("L2", "L3", "M1"):
        trend = rank(sum(rank(x[k]).fillna(0) for k in ("year", "over200", "peak")))
    if name in ("L1", "L2"):
        if company is None or company.empty:
            return pd.Series(dtype=float)
        known = rank(company.reindex(x.index)).dropna()
    s = {
        "S1": lambda: -x["rsi2"][x["above200"] & (x["rsi2"] < 10)],
        "S2": lambda: -x["week"][x["above200"] & (x["week"] < 0)],
        "S3": lambda: x["volume1"][(x["day"] >= 0.03) & x["top20"] & (x["volume1"] >= 2)],
        "M1": lambda: trend, "M2": lambda: x["volume10"][x["top60"] & (x["volume10"] >= 1.5)], "M3": lambda: x["quarter"],
        "L1": lambda: known, "L2": lambda: known + trend.reindex(known.index), "L3": lambda: trend,
    }[name]()
    return s.dropna().sort_values(ascending=False, kind="stable")


def decide(books: dict[str, Sleeve], x: pd.DataFrame, company: pd.Series | None, entry: str, weekly: bool, stamp: str = "", choice=choose, picks: dict | None = None) -> list[dict]:
    """After a close: schedule exits, raise stops, write orders for the open of `entry`. Returns the new orders."""
    ok = x[x["traded"] & (x["price"] >= MIN_PRICE) & (x["bars"] >= BARS - 3) & (x["atr"] > 0)]
    ok = ok.sort_values("money", ascending=False)
    atr, cost = x["atr"].where(x["traded"]), cost_per_side(x["money"], TIERS)
    taken, rows = set().union(*(b.held() for b in books.values())), []
    for name, b in books.items():
        spec = SLEEVES[name]
        if not (weekly or spec["daily"]):
            continue
        s = choice((picks or {}).get(name, spec["pick"]), ok.head(spec["top"]), company)
        keep = set(s.index[:KEEP]) if name == "long" and len(s) >= KEEP else None
        b.maintain(lambda k: float(atr.get(k, np.nan)) if atr.get(k, np.nan) > 0 else None, keep)
        for k in [k for k in s.index[:POOL] if k not in taken][: max(0, b.free_slots())]:
            b.orders.append(Order(k, entry, float(atr[k]), float(cost[k]), float(x["price"][k]), stamp))
            taken.add(k)
            rows.append({"decided_at": stamp, "entry": entry, "sleeve": name, "symbol": k, "price": round(float(x["price"][k]), 4), "atr": round(float(atr[k]), 4), "score": round(float(s[k]), 4)})
    return rows
