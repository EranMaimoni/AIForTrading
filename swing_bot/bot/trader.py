"""Paper book "trader": short, medium and long trades side by side, every one of them closed sooner or later (protocol 20).

    python -m bot.trader run        after the New York close: replay the sessions since the last run, decide for the next open
    python -m bot.trader look       the same picture and candidates, nothing is written
    python -m bot.trader veto SYMBOL --why ... --source URL     cancel a waiting purchase because of a fact in the news
    python -m bot.trader today      the daily message: the last session against SPY, what was bought and sold, what waits
    python -m bot.trader report     rewrite the report from the ledger

Three sleeves with their own money, slots and exits (SLEEVES). Idle money sits in SPY, so the difference from SPY comes
only from the trades. The research simulation (research/trader_rounds.py) runs these same functions day by day.
Nothing is ever sent to a broker.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import company
from . import metrics
from .broker import Book, Order, Rules
from .dynamic import Market
from .indicators import cost_per_side, wilder
from .prices import fetch, load_panel
from .run import append_csv, check_data, last_complete_session, next_open, week_of
from .us_calendar import decision_session, next_session

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "state" / "trader"
LIQUID, LIST_DAYS, HISTORY_DAYS = 1500, 28, 460          # the list of the most traded stocks is made again every four weeks
CAPITAL, COMMISSION, SPY_COST = 50_000.0, 2.5, 0.0002
# Idle money sits in CSPX, the accumulating Irish fund of the S&P 500 (London, in dollars). Its dividends are taxed 15% inside
# the fund. The prices are those of SPY, because they fit the New York open: SPY less this tax gave 13.29% a year since 2011
# and CSPX itself 13.31%. Dividends of stocks and of American funds are taxed 25% at the source.
FUND_TAX, STOCK_TAX = 0.15, 0.25
TIERS = [(200e6, 0.0005), (50e6, 0.001), (20e6, 0.0015), (0, 0.0025)]
MIN_PRICE, BARS, KEEP, POOL = 5.0, 253, 200, 50
SLEEVES = {
    "short": {"label": "קצרות", "share": 0.2, "pick": "S2+best", "top": 500, "daily": True, "rules": Rules(3, 3, 3, 0, 10, COMMISSION)},
    "medium": {"label": "בינוניות", "share": 0.3, "pick": "M3+sum", "top": 1000, "daily": False, "rules": Rules(5, 5, 10, 5, 60, COMMISSION)},
    "long": {"label": "ארוכות", "share": 0.5, "pick": "L1", "top": 1000, "daily": False, "rules": Rules(7, 5, 0, 5, 252, COMMISSION)},
}

FUNDS = {"SPY": "S&P 500", "QQQ": 'נאסד"ק 100', "IWM": "חברות קטנות", "SMH": "שבבים", "XLK": "טכנולוגיה", "XLF": "פיננסים", "XLE": "אנרגיה", "XLV": "בריאות",
         "XLI": "תעשייה", "XLY": "צריכה מחזורית", "XLP": "צריכה בסיסית", "XLU": "חשמל ומים", "XLB": "חומרים", "XLRE": 'נדל"ן', "XLC": "תקשורת", "IBIT": "ביטקוין", "ETHA": "את'ריום"}
# Index, sector and crypto funds compete with the stocks for the short and medium slots (protocol 21), and one medium slot
# is kept for the best of them (protocol 22). The long score needs a company.
FUND_SLOTS = 1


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
        tax = STOCK_TAX * p.shares * bar["dividend"]
        self.cash, p.dividends = self.cash - tax, p.dividends - tax
        self._idle += self.cash - before              # a dividend is swept without a separate order

    def _close(self, p, session, price, reason, closed) -> None:
        super()._close(p, session, price, reason, closed)
        closed[-1] |= {"stop": round(p.stop, 4), "target": round(p.target, 4), "high_close": round(p.high_close, 4)}      # for the journal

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
        "year": c.iloc[-22] / c.iloc[0] - 1, "over200": last / mean200, "peak": last / c.max(), "calm": -vol,
    })
    return out.replace([np.inf, -np.inf], np.nan)


def rank(x: pd.Series) -> pd.Series:
    return x.rank(pct=True) - 0.5


def choose(name: str, x: pd.DataFrame, company: pd.Series | None) -> pd.Series:
    """Score of the stocks that pass the rule, best first. A suffix asks for good company information too (protocol 23)."""
    name, _, need = name.partition("+")
    if need:
        if company is None or company.empty:
            return pd.Series(dtype=float)
        s, known, fund = choose(name, x, None), company.reindex(x.index), pd.Series(x.index.isin(list(FUNDS)), index=x.index)
        good = {"half": known >= known.median(), "best": known.rank(ascending=False) <= KEEP, "sum": known.notna()}[need] | fund
        s = s[good.reindex(s.index)]
        if need == "sum":
            s = rank(s) + rank(known).reindex(s.index).fillna(0)
        return s.sort_values(ascending=False, kind="stable")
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


def decide(books: dict[str, Sleeve], x: pd.DataFrame, company: pd.Series | None, entry: str, due: set[str], stamp: str = "", choice=choose, picks: dict | None = None, log: dict | None = None) -> list[dict]:
    """After a close, for the sleeves in `due`: schedule exits, raise stops, write orders for the open of `entry`. `log`: gets the ranking of every sleeve."""
    ok = x[x["traded"] & (x["price"] >= MIN_PRICE) & (x["bars"] >= BARS - 3) & (x["atr"] > 0)]
    fund = ok.index.isin(list(FUNDS))
    funds, ok = ok[fund], ok[~fund].sort_values("money", ascending=False)
    atr, cost = x["atr"].where(x["traded"]), cost_per_side(x["money"], TIERS)
    taken, rows = set().union(*(b.held() for b in books.values())), []
    for name, b in books.items():
        spec = SLEEVES[name]
        if name not in due:
            continue
        s = choice((picks or {}).get(name, spec["pick"]), pd.concat([ok.head(spec["top"]), funds]), company)
        if log is not None:
            log[name] = list(s.index)
        keep = set(s.index[:KEEP]) if name == "long" and len(s) >= KEEP else None
        b.maintain(lambda k: float(atr.get(k, np.nan)) if atr.get(k, np.nan) > 0 else None, keep)
        free, best = max(0, b.free_slots()), [k for k in s.index[:POOL] if k not in taken]
        if name == "medium" and FUND_SLOTS > sum(k in FUNDS for k in b.held()):
            mine = [k for k in s.index if k in FUNDS and k not in taken and s[k] > 0 and x["above200"][k]][:FUND_SLOTS]
            best = mine + [k for k in best if k not in mine]
        for k in best[:free]:
            b.orders.append(Order(k, entry, float(atr[k]), float(cost[k]), float(x["price"][k]), stamp))
            taken.add(k)
            rows.append({"decided_at": stamp, "entry": entry, "sleeve": name, "symbol": k, "price": round(float(x["price"][k]), 4), "atr": round(float(atr[k]), 4), "score": round(float(s[k]), 4)})
    return rows


def best_known(x: pd.DataFrame, scores: pd.Series) -> list[str]:
    """The stocks that the short sleeve may buy until the next download: the KEEP best scores of its own most traded stocks."""
    ok = x[x["traded"] & (x["price"] >= MIN_PRICE) & (x["bars"] >= BARS - 3) & (x["atr"] > 0) & ~x.index.isin(list(FUNDS))]
    return sorted(scores.reindex(ok["money"].nlargest(SLEEVES["short"]["top"]).index).dropna().nlargest(KEEP).index)


# ---------------------------------------------------------------------- the nightly run
def liquid(state: Path, last, universe: pd.DataFrame, workers: int = 8) -> list[str]:
    """The LIQUID most traded stocks; the whole market is looked at once in LIST_DAYS."""
    path = state / "liquid.csv"
    if path.exists():
        x = pd.read_csv(path, keep_default_na=False)
        if (pd.Timestamp(last) - pd.Timestamp(x["made"].iloc[0])).days < LIST_DAYS:
            return list(x["symbol"])
    start = str(last - timedelta(days=45))

    def money(k):
        try:
            b = fetch(k, start, str(last))
        except ConnectionError:
            return None
        return None if b is None or len(b) < 15 else float(b["dollar_volume"].tail(20).median())

    with ThreadPoolExecutor(workers) as pool:
        m = pd.Series(list(pool.map(money, universe["symbol"])), index=universe["symbol"], dtype=float)
    if m.notna().mean() < 0.75:
        raise RuntimeError(f"only {m.notna().sum()} of {len(m)} stocks answered")
    best = m.dropna().sort_values(ascending=False).index[:LIQUID]
    state.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": best, "made": str(last)}).to_csv(path, index=False)
    return list(best)


def picture(panel) -> pd.DataFrame:
    """`measure` in the dollars quoted at the last close."""
    f = panel["factor"].ffill()
    f = f / f.iloc[-1]
    return measure(panel["close"] * f, panel["high"] * f, panel["low"] * f, panel["dollar_volume"])


def from_first_open(m: pd.DataFrame, first: str | None) -> pd.DataFrame:
    """The money enters SPY at the open of the first session, so the night before it belongs to nobody."""
    if first and pd.Timestamp(first) in m.index:
        m.loc[pd.Timestamp(first), "overnight"] = 1.0
    return m


def moves(spy: pd.DataFrame) -> pd.DataFrame:
    a = spy[["open", "close"]].mul(spy["factor"], axis=0)
    tax = FUND_TAX * spy["dividend"] / spy["close"].shift() if "dividend" in spy else 0.0
    return pd.DataFrame({"overnight": a["open"] / a["close"].shift() - tax, "intraday": a["close"] / a["open"]})


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    s["books"] = {b["name"]: Sleeve.from_dict(b) for b in s["books"]}
    return s


def followed_by_news(now: datetime) -> set[str]:
    """Stocks that the news stopped lately: their prices are still needed, also when they are no longer among the most traded."""
    f = ROOT / "state" / "news" / "verdicts.csv"
    v = pd.read_csv(f, dtype=str) if f.exists() else pd.DataFrame(columns=["entry", "symbol"])
    return set(v["symbol"][v["entry"] >= str((now - timedelta(days=95)).date())])


def due_now(state: dict, last, entry: str) -> set[str]:
    """Weekly sleeves decide once a week from Tuesday's close on, and at the very first run. The daily sleeve never acts on an old close."""
    out = set()
    for name, spec in SLEEVES.items():
        if state["decided"].get(name) == str(last):
            continue
        if spec["daily"]:
            if entry == str(next_session(last)):
                out.add(name)
        elif name not in state["decided"] or (week_of(state["decided"][name]) != week_of(last) and last >= decision_session(last)):
            out.add(name)
    return out


def run(now: datetime, folder: Path = STATE, write: bool = True, need_information: bool = False) -> dict:
    """`need_information`: download the facts about companies even when the long sleeve does not need them tonight."""
    universe = pd.read_csv(ROOT / "universe.csv", keep_default_na=False)
    names = dict(zip(universe["symbol"], universe["name"])) | FUNDS
    last, entry = last_complete_session(now), str(next_open(now))
    state = load(folder / "state.json") or {"started": str(last), "first": str(next_open(now)), "last_session": str(last), "spy": CAPITAL, "decided": {}, "books": new_books()}
    books = state["books"]
    vetoes = pd.read_csv(folder / "vetoes.csv", keep_default_na=False) if (folder / "vetoes.csv").exists() else pd.DataFrame(columns=["symbol"])
    wanted = sorted(set(liquid(folder, last, universe)) | set(vetoes["symbol"]) | followed_by_news(now) | set(FUNDS) | set().union(*(b.held() for b in books.values())))
    start = min(pd.Timestamp(last), pd.Timestamp(state["last_session"])) - timedelta(days=HISTORY_DAYS)
    panel, spy, failed = load_panel(wanted, str(start.date()), str(last), 8)
    check_data(panel, spy, failed, len(wanted), last)
    bills = fetch("^IRX", str(last - timedelta(days=15)), str(last))
    if bills is not None and len(bills.dropna(subset=["close"])):
        state["bills"] = round(float(bills["close"].dropna().iloc[-1]), 2)      # for the Sharpe ratio

    trades, equity, m = [], [], from_first_open(moves(spy), state.get("first"))
    for t in panel.sessions[panel.sessions > state["last_session"]]:
        before, spy_before = sum(b.equity for b in books.values()), state["spy"]
        for b in books.values():
            trades += b.session(str(t.date()), lambda k: panel.bar(k, t), dict(m.loc[t]))
        state["spy"] *= m.loc[t].prod()
        state["last_session"] = str(t.date())
        total = sum(b.equity for b in books.values())
        equity.append({"date": str(t.date()), "trader": round(total, 2), "spy": round(state["spy"], 2), "trader_day_pct": round(100 * (total / before - 1), 3), "spy_day_pct": round(100 * (state["spy"] / spy_before - 1), 3)} | {k: round(b.equity, 2) for k, b in books.items()})

    due, parts, rows, log = due_now(state, last, entry), None, [], {}
    leaving = {(k, p.symbol) for k, b in books.items() for p in b.positions if p.exit_reason}
    if due & {"medium", "long"} or need_information:
        try:
            parts = company.parts(Market(panel, spy, MIN_PRICE), last, company.download(last), panel.values["split"])
        except ConnectionError as e:
            print(e)
        if parts is None or parts.empty:
            print("no fresh company information: the medium and long sleeves wait for the next run")
            due -= {"medium", "long"}
    x, stamp = picture(panel), now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    if due:                                                  # between the weekly downloads the short sleeve uses the last list of the best companies
        scores = pd.Series(1.0, index=state.get("best", [])) if parts is None or parts.empty else company.total(parts)
        if parts is not None and len(parts):
            state["best"] = best_known(x, scores)
        rows = decide(books, x, scores, entry, due, stamp, log=log)
        state["decided"] |= {k: str(last) for k in due}
    rows = [r | {"name": names.get(r["symbol"], "")} for r in rows]
    if write:
        folder.mkdir(parents=True, exist_ok=True)
        append_csv(folder / "trades.csv", trades)
        append_csv(folder / "equity.csv", equity)
        append_csv(folder / "decisions.csv", rows)
        if len(vetoes):
            follow(vetoes, panel, spy).to_csv(folder / "vetoes_followed.csv", index=False)
        save(state, folder)
    return {"state": state, "orders": rows, "trades": trades, "equity": equity, "due": due, "log": log, "leaving": leaving,
            "market": {"last": last, "entry": entry, "panel": panel, "spy": spy, "picture": x, "parts": parts, "stamp": stamp, "on_time": entry == str(next_session(last))}}


def save(state: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "state.json").write_text(json.dumps(state | {"books": [b.to_dict() for b in state["books"].values()]}, separators=(",", ":")))
    (folder / "REPORT.md").write_text(render(state, folder))
    if (folder / "equity.csv").exists():
        from . import chart
        chart.draw(folder)


def veto(symbol: str, why: str, source: str, now: datetime, folder: Path = STATE) -> dict:
    """Cancel a waiting purchase, only before its open. The slot stays in SPY until the next decision."""
    state = load(folder / "state.json")
    found = [(k, o) for k, b in state["books"].items() for o in b.orders if o.symbol == symbol]
    if not found:
        raise SystemExit(f"{symbol} is not waiting to be bought")
    name, order = found[0]
    if order.session < str(next_open(now)):
        raise SystemExit(f"{symbol} was already bought at the open of {order.session}")
    if not why.strip() or not source.startswith("http"):
        raise SystemExit("a veto needs a fact and a link")
    state["books"][name].orders.remove(order)
    row = {"decided_at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "entry": order.session, "sleeve": name, "symbol": symbol, "why": why, "source": source}
    append_csv(folder / "vetoes.csv", [row])
    save(state, folder)
    return row


def follow(vetoes: pd.DataFrame, panel, spy: pd.DataFrame) -> pd.DataFrame:
    """Return of every vetoed stock and of SPY, from the open at which it would have been bought, at most as long as its sleeve holds."""
    rows, f = [], panel["factor"]
    for v in vetoes.itertuples():
        if v.symbol not in f:
            continue
        b = pd.DataFrame({"open": panel["open"][v.symbol] * f[v.symbol], "close": panel["close"][v.symbol] * f[v.symbol]})
        b = b[b.index >= v.entry].dropna().head(SLEEVES[v.sleeve]["rules"].max_sessions)
        if len(b):
            s = spy.loc[b.index]
            rows.append({"symbol": v.symbol, "entry": v.entry, "sessions": len(b), "return_pct": round(100 * (b["close"].iloc[-1] / b["open"].iloc[0] - 1), 2),
                         "spy_pct": round(100 * (s["close"].iloc[-1] * s["factor"].iloc[-1] / (s["open"].iloc[0] * s["factor"].iloc[0]) - 1), 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- report
WHY = {"stop": "סטופ", "target": "יעד רווח", "time": "נגמר הזמן", "rank": "הציון ירד", "average": "ירדה מתחת לממוצע 200", "resize": "שינוי גודל", "market": "השוק חצה את ממוצע 200", "delisted": "הפסיקה להיסחר", "idea": "המחקר הוציא אותה"}


def pct(x: float, digits: int = 2) -> str:
    return f"\u200e{x:+.{digits}f}%"


def verdict(e: pd.DataFrame) -> tuple[float, float]:
    """Yearly difference from SPY in percent and its t value, from weeks of five sessions."""
    w = (np.log1p(e["trader_day_pct"] / 100) - np.log1p(e["spy_day_pct"] / 100)).groupby(np.arange(len(e)) // 5).sum()
    return 5200 * w.mean(), w.mean() / w.std() * len(w) ** 0.5 if len(w) > 2 and w.std() > 0 else float("nan")


def render(state: dict, folder: Path) -> str:
    csv = lambda n: pd.read_csv(folder / n, keep_default_na=False) if (folder / n).exists() else pd.DataFrame()
    e, tr, de, books = csv("equity.csv"), csv("trades.csv"), csv("decisions.csv"), state["books"]
    names = dict(zip(de["symbol"], de["name"])) if len(de) else {}
    total = sum(b.equity for b in books.values())
    L = ["# הסוחר - נייר בלבד", "", f"עסקאות קצרות, בינוניות וארוכות בתיק אחד של {CAPITAL:,.0f}$, מול S&P 500. התחיל בפתיחה של {state.get('first', state['started'])}. הכללים ב-[`TRADER.md`](../../TRADER.md).", "",
         "| | שווי | מההתחלה |", "|---|---|---|", f"| **הבוט** | {total:,.0f}$ | {pct(100 * (total / CAPITAL - 1))} |", f"| S&P 500 | {state['spy']:,.0f}$ | {pct(100 * (state['spy'] / CAPITAL - 1))} |", f"| **הפרש** | | {pct(100 * (total - state['spy']) / CAPITAL)} |", ""]
    if len(e):
        g, t = verdict(e)
        L += [f"ימי מסחר: {len(e)}. הבוט ניצח ב-{int((e['trader_day_pct'] > e['spy_day_pct']).sum())} מהם. " + (f"קצב מול S&P: {pct(g, 1)} לשנה, t={t:.1f}." if len(e) >= 60 else "מוקדם מדי למסקנה."), "", "![הבוט מול S&P 500](chart.png)", "", "## יום אחרי יום", "", "| יום | הבוט | S&P 500 | הפרש ביום | הפרש מצטבר |", "|---|---|---|---|---|"]
        L += [f"| {r.date} | {pct(r.trader_day_pct)} | {pct(r.spy_day_pct)} | {pct(r.trader_day_pct - r.spy_day_pct)} | {pct(100 * (r.trader - r.spy) / CAPITAL)} |" for r in e.tail(30).iloc[::-1].itertuples()] + [""]
    L += ["## לפי סוג עסקה", "", "| סוג | תשואה | מול S&P | עסקאות שנסגרו | הצליחו | ממוצע לעסקה |", "|---|---|---|---|---|---|"]
    for k, b in books.items():
        base = CAPITAL * SLEEVES[k]["share"]
        r = tr[tr["book"] == k]["return_pct"].astype(float) if len(tr) else pd.Series(dtype=float)
        L.append(f"| {SLEEVES[k]['label']} | {pct(100 * (b.equity / base - 1))} | {pct(100 * (b.equity / base - state['spy'] / CAPITAL))} | {len(r)} | " + (f"{100 * (r > 0).mean():.0f}% | {pct(r.mean())} |" if len(r) else "- | - |"))
    held = [(k, p) for k, b in books.items() for p in b.positions]
    if held:
        L += ["", "## מוחזקות עכשיו", "", "| מניה | סוג | קנייה | מחיר קנייה | עכשיו | תוצאה | סטופ | יעד | ימים, מתוך |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {p.symbol} {names.get(p.symbol, '')} | {SLEEVES[k]['label']} | {p.entry_session} | {p.entry_price:,.2f} | {p.last_close:,.2f} | {pct(100 * (p.last_close / p.entry_price - 1), 1)} | {p.stop:,.2f} | {f'{p.target:,.2f}' if p.target else '-'} | {p.sessions_held}, {books[k].rules.max_sessions} |" + (" נמכרת בפתיחה הבאה" if p.exit_reason else "") for k, p in held]
    orders = [(k, o) for k, b in books.items() for o in b.orders]
    if orders:
        L += ["", f"## קניות לפתיחה של {min(o.session for _, o in orders)}", "", "| מניה | סוג | מחיר אחרון | סטופ משוער | יעד משוער |", "|---|---|---|---|---|"]
        for k, o in orders:
            r = books[k].rules
            L.append(f"| {o.symbol} {names.get(o.symbol, '')} | {SLEEVES[k]['label']} | {o.ref_price:,.2f} | {o.ref_price - r.stop_atr * o.atr:,.2f} | {f'{o.ref_price + r.target_atr * o.atr:,.2f}' if r.target_atr else '-'} |")
    ve = csv("vetoes.csv")
    if len(ve):
        done = csv("vetoes_followed.csv") if (folder / "vetoes_followed.csv").exists() and (folder / "vetoes_followed.csv").stat().st_size > 2 else pd.DataFrame()
        after = {(q.symbol, q.entry): f"{pct(q.return_pct, 1)} מול {pct(q.spy_pct, 1)}" for q in done.itertuples()} if len(done) else {}
        L += ["", "## נפסלו לפני קנייה בגלל חדשות", "", "| מניה | הייתה נקנית | למה | מאז, מול S&P |", "|---|---|---|---|"]
        L += [f"| {v.symbol} | {v.entry} | [{v.why}]({v.source}) | {after.get((v.symbol, v.entry), '-')} |" for v in ve.tail(20).iloc[::-1].itertuples()]
    if len(tr):
        L += ["", "## עסקאות אחרונות שנסגרו", "", "| מניה | סוג | קנייה | מכירה | סיבה | תוצאה אחרי עלויות |", "|---|---|---|---|---|---|"]
        L += [f"| {r.symbol} | {SLEEVES[r.book]['label']} | {r.entry} | {r.exit} | {WHY[r.reason]} | {pct(float(r.return_pct), 1)} |" for r in tr.tail(25).iloc[::-1].itertuples()]
    return "\n".join(L + [""])


def risk_line(e: pd.DataFrame, bills: float) -> str:
    a, b = metrics.measures(e["trader"], e["spy"], CAPITAL, bills), metrics.measures(e["spy"], e["spy"], CAPITAL, bills)
    line = f"**סיכון:** הנפילה הגדולה {pct(a['fall'], 1)}, במדד {pct(b['fall'], 1)}."
    return line + (f" שארפ {a['sharpe']:.2f}, במדד {b['sharpe']:.2f}." if a["sharpe"] is not None and b["sharpe"] is not None else f" שארפ יוצג אחרי {metrics.LEAST} ימי מסחר.")


def today(state: dict, folder: Path, yard: list[tuple[str, list[float]]] = ()) -> str:
    """The daily message in Hebrew, computed only from the ledger: first the trades, then the comparison (the chart is sent with it)."""
    csv = lambda n: pd.read_csv(folder / n, keep_default_na=False) if (folder / n).exists() else pd.DataFrame()
    e, tr, books, day = csv("equity.csv"), csv("trades.csv"), state["books"], state["last_session"]
    name = lambda k: f"{k} ({FUNDS[k]})" if k in FUNDS else k
    total, held = sum(b.equity for b in books.values()), [(k, p) for k, b in books.items() for p in b.positions]
    if e.empty:
        L = [f"**הבוט עוד לא התחיל לסחור.** {CAPITAL:,.0f}$ מוכנים.", ""]
    else:
        L = [f"**העסקאות של {day}**", ""]
        sold = tr[tr["exit"] == day] if len(tr) else tr
        done = [f"| קנייה | {name(p.symbol)} | {SLEEVES[k]['label']} | {p.entry_price:,.2f}$ | {p.shares * p.entry_price:,.0f}$ | |" for k, p in held if p.entry_session == day]
        done += [f"| קנייה | {name(t.symbol)} | {SLEEVES[t.book]['label']} | {float(t.entry_price):,.2f}$ | {float(t.shares) * float(t.entry_price):,.0f}$ | |" for t in sold.itertuples() if t.entry == day]
        done += [f"| מכירה, {WHY[t.reason]} | {name(t.symbol)} | {SLEEVES[t.book]['label']} | {float(t.exit_price):,.2f}$ | {float(t.shares) * float(t.exit_price):,.0f}$ | {pct(float(t.return_pct), 1)}, \u200e{float(t.pnl):+,.0f}$ |" for t in sold.itertuples()]
        L += ["| פעולה | מניה | סוג | מחיר | סכום | תוצאה |", "|---|---|---|---|---|---|"] + done if done else ["לא בוצעו עסקאות."]
        from . import journal
        bought, out = journal.reasons(folder.parent / "journal")
        why = [(name(p.symbol), "נקנתה", bought.get((k, p.symbol, day))) for k, p in held if p.entry_session == day]
        for t in sold.itertuples():
            why += [(name(t.symbol), "נקנתה", bought.get((t.book, t.symbol, t.entry))), (name(t.symbol), "נמכרה", out.get((t.book, t.symbol, t.entry)))]
        L += ["", "**למה:**", ""] + [f"- **{q}** {what}: " + re.sub(r"(?<![א-ת\d])([+-]\d)", "\u200e\\1", text) for q, what, text in why if text] if any(w[2] for w in why) else []
        x = e.iloc[-1]
        L += ["", "**מול המדדים**", "", "| | היום | מההתחלה | שווי |", "|---|---|---|---|",
              f"| **הבוט** | {pct(x.trader_day_pct)} | {pct(100 * (total / CAPITAL - 1))} | {total:,.0f}$ |",
              f"| S&P 500 | {pct(x.spy_day_pct)} | {pct(100 * (state['spy'] / CAPITAL - 1))} | {state['spy']:,.0f}$ |",
              *(f"| {n} | {pct(100 * (v[-1] / ([CAPITAL] + v)[-2] - 1))} | {pct(100 * (v[-1] / CAPITAL - 1))} | {v[-1]:,.0f}$ |" for n, v in yard if len(v) == len(e)),
              f"| **הפרש מ-S&P 500** | {pct(x.trader_day_pct - x.spy_day_pct)} | {pct(100 * (total - state['spy']) / CAPITAL)} | \u200e{total - state['spy']:+,.0f}$ |", "",
              f"הבוט ניצח ב-{int((e['trader_day_pct'] > e['spy_day_pct']).sum())} מ-{len(e)} ימים.", "", risk_line(e, state.get("bills", 0.0)), ""]
    wait = [f"{name(o.symbol)} {SLEEVES[k]['label']}" for k, b in books.items() for o in b.orders]
    for title, items in (("יימכרו בפתיחה הבאה", [p.symbol for _, p in held if p.exit_reason]), ("ייקנו בפתיחה הבאה", wait)):
        L.append(f"- **{title}:** " + (", ".join(items) or "אין"))
    if held:
        g = sorted(((p.last_close / p.entry_price - 1) * 100, p.symbol) for _, p in held)
        L.append(f"- **מוחזקות:** {len(held)}. הטובה מאז הקנייה {g[-1][1]} {pct(g[-1][0], 1)}, החלשה {g[0][1]} {pct(g[0][0], 1)}")
    return "\n".join(L)


def main(argv=None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("run", "look", "report", "veto", "today"))
    ap.add_argument("symbol", nargs="?")
    ap.add_argument("--why", default="")
    ap.add_argument("--source", default="")
    a, now = ap.parse_args(argv), now or datetime.now(timezone.utc)
    if a.command == "report":
        (STATE / "REPORT.md").write_text(render(load(STATE / "state.json"), STATE))
        return 0
    if a.command == "today":
        from . import chart, league, news, weekly, yardsticks
        state, table = load(STATE / "state.json"), league.load(league.STATE / "state.json")
        dates = list(pd.read_csv(STATE / "equity.csv")["date"]) if (STATE / "equity.csv").exists() else []
        yard = [(n, yardsticks.worth(k, dates)) for k, n in yardsticks.FUNDS.items()]
        print(today(state, STATE, yard))
        print("\n" + (league.today(table) if table else "הליגה עוד לא התחילה."))
        print("\n" + news.today())
        print("\n" + weekly.today())
        picture_file = chart.draw(STATE, yard=yard)
        if picture_file:
            print("chart:", picture_file)
        return 0
    if a.command == "veto":
        print("cancelled:", veto(a.symbol, a.why, a.source, now))
        return 0
    from . import journal, league, lessons, news, weekly   # they are built on this module
    table, last = league.load(league.STATE / "state.json"), last_complete_session(now)
    r = run(now, write=a.command == "run", need_information=table is None or league.due(table, last))
    league.run(r["market"], write=a.command == "run")
    if a.command == "run":
        try:
            print("journal:", journal.write(r))
        except Exception as e:                       # the ledgers are already saved, and `python -m bot.journal` says what is missing
            print("JOURNAL FAILED, the trades themselves are saved:", repr(e))
    try:
        weekly.run(r["market"], write=a.command == "run")
    except Exception as e:                           # the other books are already saved, and the next run plays the missed sessions
        print("WEEKLY FAILED, its bots wait for the next run:", repr(e))
    if a.command == "run":
        try:
            print("lessons:", lessons.follow(r["market"]["panel"], r["market"]["spy"]), "stocks followed after their decision")
            (lessons.STATE).mkdir(parents=True, exist_ok=True)
            (lessons.STATE / "REPORT.md").write_text(lessons.text(lessons.summary()))
        except Exception as e:
            print("LESSONS FAILED, they are filled again on the next run:", repr(e))
    followed = news.follow(r["market"]["panel"])
    if a.command == "run" and len(followed):
        followed.to_csv(news.STATE / "followed.csv", index=False)
    print("decided:", sorted(r["due"]) or "nothing due", "| closed trades:", len(r["trades"]))
    for x in r["equity"][-3:]:
        print(f"{x['date']}: trader {x['trader_day_pct']:+.2f}%, SPY {x['spy_day_pct']:+.2f}% | since the start {x['trader'] / CAPITAL * 100 - 100:+.2f}% against {x['spy'] / CAPITAL * 100 - 100:+.2f}%")
    for x in r["orders"]:
        print(f"buy at the open of {x['entry']}: {x['sleeve']:6} {x['symbol']:6} {x['name'][:40]:40} last {x['price']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
