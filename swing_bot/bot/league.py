"""Fifty paper bots with different strategies, and fifty that choose at random (protocol 24).

Every bot has its own 50,000 dollars, pays 2.5 dollars an order and keeps idle money in SPY. `python -m bot.trader run`
plays the league every night on the prices it has already downloaded; `python -m bot.league report` rewrites the table.
The random bots show how good pure luck looks: the best of fifty always looks clever. Nothing is ever sent to a broker.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import trader as T
from .broker import Order, Rules
from .indicators import cost_per_side

STATE = T.ROOT / "state" / "league"
CAPITAL, SLOTS, RANDOM, TEAM = 50_000.0, 10, 50, 5
TERMS = {"short": ("קצר", (3, 3, 0, 10)), "medium": ("בינוני", (5, 10, 5, 60)), "long": ("ארוך", (5, 0, 5, 252))}
# name: (label, ranks every stock, needs company information)
WAYS = {
    "dip": ("ירידה חדה במניה חזקה", False, False), "burst": ("זינוק עם מחזור", False, False), "trend": ("מגמה ארוכה", True, False),
    "volume": ("שיא עם מחזור", False, False), "strength": ("חוזק ב-3 חודשים", True, False), "year": ("חוזק בשנה", True, False),
    "calm": ("מניות רגועות", True, False), "fallen": ("נפלו ומתאוששות", False, False),
    "company": ("כל המידע על החברה", True, True), "analysts": ("אנליסטים", True, True), "report": ("הדוח האחרון", True, True),
    "soon": ("דוח מתקרב", False, True), "options": ("אופציות", True, True),
    "company_trend": ("מידע ומגמה", True, True), "company_dip": ("מידע וירידה חדה", False, True),
}
SECTORS = ("XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC")
# name: (label, funds, slots, way, term)
FUND_BOTS = {
    "sectors": ("סקטורים חזקים", SECTORS, 3, "strength", "medium"), "indexes": ("המדד החזק", ("SPY", "QQQ", "IWM", "SMH"), 1, "strength", "medium"),
    "crypto": ("קריפטו במגמה", ("IBIT", "ETHA"), 2, "strength", "medium"), "funds": ("כל הקרנות, חוזק", tuple(T.FUNDS), 5, "strength", "medium"),
    "funds_dip": ("כל הקרנות, אחרי ירידה", tuple(T.FUNDS), 5, "dip", "short"),
}


def label(bot: str) -> str:
    way, _, term = bot.partition("-")
    return FUND_BOTS[way][0] if way in FUND_BOTS else f"{WAYS[way][0]}, {TERMS[term][0]}" if way in WAYS else f"אקראי {term}"


def new_books(random: int = RANDOM) -> dict[str, T.Sleeve]:
    def rules(slots, term):
        stop, target, trail, days = TERMS[term][1]
        return Rules(slots, stop, target, trail, days, T.COMMISSION)
    b = {f"{w}-{t}": rules(SLOTS, t) for w in WAYS for t in TERMS} | {k: rules(v[2], v[4]) for k, v in FUND_BOTS.items()}
    b |= {f"random-{k:02d}": rules(SLOTS, list(TERMS)[k % 3]) for k in range(random)}
    return {k: T.Sleeve(k, CAPITAL, r) for k, r in b.items()}


def strategies(books) -> list[str]:
    return [k for k in books if not k.startswith("random-")]


def order(way: str, x: pd.DataFrame, parts: pd.DataFrame | None) -> pd.Series:
    """The stocks that a way of choosing likes, best first."""
    if WAYS[way][2]:
        if parts is None or parts.empty:
            return pd.Series(dtype=float)
        p = parts[parts.index.isin(x.index)]
        everything = p.sum(axis=1)
        s = {
            "company": lambda: everything, "analysts": lambda: p[["rank", "rev4", "rev12", "recent", "sales12"]].sum(axis=1),
            "report": lambda: p[["surprise", "reaction"]].sum(axis=1), "soon": lambda: everything[p["soon"] > p["soon"].median() + 1e-6],
            "options": lambda: p["cheapvol"], "company_trend": lambda: T.rank(everything) + T.choose("M1", x, None).reindex(p.index).fillna(0),
            "company_dip": lambda: T.choose("S2", x.reindex(everything.nlargest(T.KEEP).index), None),
        }[way]()
    else:
        s = {
            "dip": lambda: T.choose("S2", x, None), "burst": lambda: T.choose("S3", x, None), "trend": lambda: T.choose("M1", x, None),
            "volume": lambda: T.choose("M2", x, None), "strength": lambda: T.choose("M3", x, None), "year": lambda: x["year"], "calm": lambda: x["calm"],
            "fallen": lambda: -x["peak"][(x["peak"] < 0.7) & (x["week"] > 0) & x["top20"]],
        }[way]()
    return s.dropna().sort_values(ascending=False, kind="stable")


def decide(books: dict[str, T.Sleeve], x: pd.DataFrame, parts: pd.DataFrame | None, entry: str, daily: bool, weekly: bool, seed: int = 0, stamp: str = "") -> None:
    """Price bots with short trades decide every day, all the others once a week."""
    ok = x[x["traded"] & (x["price"] >= T.MIN_PRICE) & (x["bars"] >= T.BARS - 3) & (x["atr"] > 0)]
    fund = ok.index.isin(list(T.FUNDS))
    funds, stocks = ok[fund], ok[~fund].sort_values("money", ascending=False).head(1000)
    atr = x["atr"].where(x["traded"]).to_dict()
    cost, price = cost_per_side(x["money"], T.TIERS).to_dict(), x["price"].to_dict()
    known, pool = {}, list(stocks.index)
    for k, b in books.items():
        way, _, term = k.partition("-")
        quick = way == "random" and int(term) % 3 == 0 or term == "short" and way in WAYS and not WAYS[way][2] or way == "funds_dip"
        if not (weekly or quick and daily):
            continue
        keep = None
        if way == "random":
            rng = np.random.default_rng([int(term), seed])
            s = [pool[i] for i in rng.choice(len(pool), min(len(pool), 40), replace=False)]
        elif way in FUND_BOTS:
            _, names, _, how, _ = FUND_BOTS[way]
            f = funds[funds.index.isin(names)]
            f = f[f["above200"]]
            z = order(how, f, None) if len(f) else pd.Series(dtype=float)
            s = list(z.index[z > 0])
        else:
            if way not in known:
                known[way] = list(order(way, stocks, parts).index)
            s = known[way]
            if WAYS[way][2] and not s:
                continue                                     # no information this week: hold what there is
            if term == "long" and WAYS[way][1] and len(s) >= T.KEEP:
                keep = set(s[:T.KEEP])
        b.maintain(lambda q: atr.get(q) if atr.get(q, 0) > 0 else None, keep)
        held = b.held()
        for q in [q for q in s[:T.POOL] if q not in held][: max(0, b.free_slots())]:
            b.orders.append(Order(q, entry, float(atr[q]), float(cost[q]), float(price[q]), stamp))


# ---------------------------------------------------------------------- the nightly round
def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    s["books"] = {b["name"]: T.Sleeve.from_dict(b) for b in s["books"]}
    return s


def run(market: dict, folder: Path = STATE, write: bool = True) -> dict:
    """`market`: what trader.run has downloaded: last, entry, panel, spy, picture, parts, stamp, on_time."""
    last, panel = market["last"], market["panel"]
    s = load(folder / "state.json") or {"started": str(last), "last_session": str(last), "spy": CAPITAL, "daily": None, "weekly": None, "trades": {}, "books": new_books()}
    books, m, rows, closed = s["books"], T.moves(market["spy"]), [], []
    for t in panel.sessions[panel.sessions > s["last_session"]]:
        for k, b in books.items():
            for c in b.session(str(t.date()), lambda q: panel.bar(q, t), dict(m.loc[t])):
                n = s["trades"].setdefault(k, [0, 0, 0.0])
                n[0], n[1], n[2] = n[0] + 1, n[1] + (c["return_pct"] > 0), round(n[2] + c["return_pct"], 3)
                if not k.startswith("random-"):
                    closed.append(c)
        s["spy"] *= m.loc[t].prod()
        s["last_session"] = str(t.date())
        rows.append({"date": str(t.date()), "SPY": round(s["spy"], 1)} | {k: round(b.equity, 1) for k, b in books.items()})
    weekly = due(s, last)
    daily = market["on_time"] and s["daily"] != str(last)
    if weekly and (market["parts"] is None or market["parts"].empty):
        weekly = False                                       # the information did not come: every weekly bot waits together
    if daily or weekly:
        decide(books, market["picture"], market["parts"], market["entry"], daily, weekly, int(str(last).replace("-", "")), market["stamp"])
        s["daily"], s["weekly"] = str(last) if daily else s["daily"], str(last) if weekly else s["weekly"]
    if write:
        folder.mkdir(parents=True, exist_ok=True)
        T.append_csv(folder / "equity.csv", rows)
        T.append_csv(folder / "trades.csv", closed)
        out = json.dumps(s | {"books": [compact(b.to_dict()) for b in books.values()]}, separators=(",", ":"))
        (folder / "state.json").write_text(out)
        (folder / "REPORT.md").write_text(render(s, folder))
    return s


def compact(v):
    return {k: compact(q) for k, q in v.items()} if isinstance(v, dict) else [compact(q) for q in v] if isinstance(v, list) else float(f"{v:.8g}") if isinstance(v, float) else v


def due(s: dict, last) -> bool:
    return s["weekly"] is None or (T.week_of(s["weekly"]) != T.week_of(last) and last >= T.decision_session(last))


# ---------------------------------------------------------------------- the table
def table(e: pd.DataFrame) -> pd.DataFrame:
    """One row per strategy: return, difference from SPY, deepest fall, and t of the weekly difference."""
    v = pd.concat([pd.DataFrame(CAPITAL, index=["start"], columns=e.columns), e])
    r = np.log(v).diff().iloc[1:]
    w = r.sub(r["SPY"], axis=0).groupby(np.arange(len(r)) // 5).sum()
    with np.errstate(all="ignore"):
        t = w.mean() / w.std() * len(w) ** 0.5
    out = pd.DataFrame({"total": 100 * (v.iloc[-1] / CAPITAL - 1), "fall": 100 * (v / v.cummax() - 1).min(), "t": t})
    out["gap"] = out["total"] - out["total"]["SPY"]
    return out.sort_values("total", ascending=False)


def render(s: dict, folder: Path) -> str:
    L = ["# הליגה: 50 בוטים על הנייר", "", f"לכל בוט {CAPITAL:,.0f}$ ואסטרטגיה אחרת. 50 בוטים נוספים בוחרים באקראי, כדי לדעת כמה טוב נראה המזל. התחילה בסגירה של {s['started']}. הכללים בפרוטוקול 24, ב-[`PROTOCOL.md`](../../PROTOCOL.md).", ""]
    if not (folder / "equity.csv").exists():
        return "\n".join(L + ["עדיין אין תוצאות.", ""])
    e = pd.read_csv(folder / "equity.csv", index_col="date")
    q, names = table(e), strategies(s["books"])
    luck = q.loc[[k for k in q.index if k.startswith("random-")]]
    mine, pct = q.loc[[k for k in q.index if k in names]], T.pct
    spy = q.loc["SPY"]
    L += [f"אחרי {len(e)} ימי מסחר:", "", "| | תשואה |", "|---|---|", f"| S&P 500 | {pct(spy.total)} |", f"| הבוט הטוב: {label(mine.index[0])} | {pct(mine.total.iloc[0])} |", f"| **האקראי הטוב ביותר** | {pct(luck.total.max())} |",
          f"| הבוט החציוני | {pct(mine.total.median())} |", f"| האקראי החציוני | {pct(luck.total.median())} |", f"| ניצחו את S&P 500 | {(mine.gap > 0).sum()} מ-{len(mine)}, ובאקראיים {(luck.gap > 0).sum()} מ-{len(luck)} |", "",
          "בוט מעניין רק אם הוא עובר את האקראי הטוב ביותר, ולאורך שנה לפחות.", "", "| מקום | אסטרטגיה | תשואה | מול S&P | נפילה | עסקאות שנסגרו | הצליחו |", "|---|---|---|---|---|---|---|"]
    for i, (k, z) in enumerate(mine.iterrows(), 1):
        n = s["trades"].get(k, [0, 0, 0])
        L.append(f"| {i} | {label(k)} | {pct(z.total)} | {pct(z.gap)} | {pct(z.fall, 1)} | {n[0]} | " + (f"{100 * n[1] / n[0]:.0f}% |" if n[0] else "- |"))
    return "\n".join(L + [""])


def today(s: dict, folder: Path = STATE) -> str:
    """Two lines for the daily message."""
    if not (folder / "equity.csv").exists():
        return "**הליגה:** 50 הבוטים מתחילים ביום המסחר הבא."
    q = table(pd.read_csv(folder / "equity.csv", index_col="date"))
    mine, luck = q.loc[[k for k in q.index if k in strategies(s["books"])]], q.loc[[k for k in q.index if k.startswith("random-")]]
    best = ", ".join(f"{label(k)} {T.pct(z.total, 1)}" for k, z in mine.head(3).iterrows())
    return f"**הליגה, מההתחלה:** {best}. S&P 500 {T.pct(q.total['SPY'], 1)}, האקראי הטוב {T.pct(luck.total.max(), 1)}. {(mine.gap > 0).sum()} מ-{len(mine)} בוטים לפני המדד. אחרון: {label(mine.index[-1])} {T.pct(mine.total.iloc[-1], 1)}."


if __name__ == "__main__":
    state = load(STATE / "state.json")
    if state is None:
        sys.exit("the league has not started")
    (STATE / "REPORT.md").write_text(render(state, STATE))
    print(today(state))
