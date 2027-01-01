"""89 paper bots with different strategies, and seventy that choose at random (protocols 24, 25 and 31).

Every bot has its own 50,000 dollars, pays 2.5 dollars an order and keeps idle money in SPY. `python -m bot.trader run`
plays the league every night on the prices it has already downloaded; `python -m bot.league report` rewrites the table.
The random bots show how good pure luck looks: the best of seventy always looks clever. Nothing is ever sent to a broker.
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import ideas as N
from . import trader as T
from . import learners, winners
from .broker import Order, Rules
from .indicators import cost_per_side
from .prices import fetch, load_panel

STATE = T.ROOT / "state" / "league"
CAPITAL, SLOTS, RANDOM = 50_000.0, 10, 70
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
# What a stock must also have, besides the main idea that ranks it (protocol 26): no bot decides by one parameter.
CHECKS = {
    "above": ("מעל ממוצע 200 יום", lambda x, good: x["above200"].astype(bool)), "up3": ("עלתה ב-3 החודשים האחרונים", lambda x, good: x["quarter"] > 0),
    "week": ("עלתה בשבוע האחרון", lambda x, good: x["week"] > 0), "volume": ("המחזור לא נמוך מהרגיל", lambda x, good: x["volume10"] >= 1),
    "info": ("המידע על החברה טוב מהחציון", lambda x, good: pd.Series(x.index.isin(good), index=x.index)),
}
ALSO = {
    "dip": ("up3", "info"), "burst": ("info",), "volume": ("info",), "trend": ("volume", "info"), "strength": ("above", "info"), "year": ("above", "info"), "calm": ("above", "info"),
    "options": ("above", "info"), "fallen": ("volume", "info"), "company": ("above", "up3"), "report": ("above", "up3"), "soon": ("above", "up3"), "analysts": ("above", "volume"),
    "company_trend": ("volume",), "company_dip": (), "buyback": ("above", "info"), "payday": ("above", "info"), "season": ("above", "info"), "overnight": ("above", "info"),
    "giants": ("above", "info"), "quiet": ("above", "info"), "turnaround": ("above", "volume"), "raise": ("up3", "info"), "gather": ("info",), "switch": ("info",),
    "january": ("week", "info"), "newcomers": ("above", "volume"),
}
# name: (label, funds, slots, way, term)
FUND_BOTS = {
    "sectors": ("סקטורים חזקים", SECTORS, 3, "strength", "medium"), "indexes": ("המדד החזק", ("SPY", "QQQ", "IWM", "SMH"), 1, "strength", "medium"),
    "crypto": ("קריפטו במגמה", ("IBIT", "ETHA"), 2, "strength", "medium"), "funds": ("כל הקרנות, חוזק", tuple(T.FUNDS), 5, "strength", "medium"),
    "funds_dip": ("כל הקרנות, אחרי ירידה", tuple(T.FUNDS), 5, "dip", "short"),
}
IDEAS = {
    "turn": "סוף חודש", "summer": "בלי הקיץ", "fomc": "ימי ריבית", "fear": "קונה בפחד", "credit": "שוק האשראי", "mix": 'מניות, זהב ואג"ח', "goods": "סחורות במגמה",
    "countries": "מדינות שנשכחו", "switch": "מחליף שיטה", "buyback": "קונות את עצמן", "turnaround": "מהפסד לרווח", "raise": "העלו דיבידנד", "payday": "לפני דיבידנד",
    "season": "החודש שלהן", "overnight": "עולות בלילה", "gather": "מחזור בלי תנועה", "january": "אפקט ינואר", "newcomers": "חדשות בבורסה", "giants": "הענקיות", "quiet": "עלייה שקטה",
    "top5": "חמש המנצחות", "top5_200": "חמש המנצחות, מעל ממוצע 200", "top3": "שלוש המנצחות", "top1": "המנצחת", "top1_200": "המנצחת, מעל ממוצע 200", "top3_200": "שלוש המנצחות, מעל ממוצע 200", "top3_own": "שלוש המנצחות, יוצא וחוזר",
    "top1_own": "המנצחת, יוצא וחוזר", "top3_half": "שלוש המנצחות, חצי סנופי", "top3_gold": 'שלוש המנצחות, זהב ואג"ח', "top3_target": "שלוש המנצחות, לפי תנודתיות", "top3_bear": 'שלוש המנצחות, אג"ח בשוק יורד', "top3_four": "שלוש המנצחות, 4 תאריכים",
    "top3_four_200": "שלוש המנצחות, 4 תאריכים, מעל ממוצע 200", "top3_calm": "שלוש המנצחות, המאוזן",
    "learn_best": "לומד: השיטה המובילה", "learn_three": "לומד: שלוש המובילות", "learn_parts": "לומד: בונה שילוב", "learn_none": "ביקורת: כל השיטות, בלי ללמוד",
}


def label(bot: str) -> str:
    way, _, term = bot.partition("-")
    if way in IDEAS:
        return IDEAS[way]
    return FUND_BOTS[way][0] if way in FUND_BOTS else f"{WAYS[way][0]}, {TERMS[term][0]}" if way in WAYS else f"אקראי {term}"


def new_books(random: int = RANDOM) -> dict[str, T.Sleeve]:
    def rules(slots, term):
        stop, target, trail, days = TERMS[term][1]
        return Rules(slots, stop, target, trail, days, T.COMMISSION)
    b = {f"{w}-{t}": rules(SLOTS, t) for w in WAYS for t in TERMS} | {k: rules(v[2], v[4]) for k, v in FUND_BOTS.items()}
    b |= {k: Rules(*v[0], T.COMMISSION) for k, v in N.PLANS.items()} | {k: Rules(*v, T.COMMISSION) for k, v in N.SCORES.items()}
    for k in range(random // 2):                             # twins: the same draw and exits, and only `informed` gets news (protocol 27)
        b |= {f"random-{k:02d}": rules(SLOTS, list(TERMS)[k % 3]), f"informed-{k:02d}": rules(SLOTS, list(TERMS)[k % 3])}
    b |= {k: Rules(n, 0, 0, 0, 0, T.COMMISSION) for k, (n, _) in winners.BOTS.items()} | {k: Rules(n, 0, 0, 0, 0, T.COMMISSION) for k, n in learners.PLACES.items()}        # last: they joined later
    return {k: T.Sleeve(k, CAPITAL, r) for k, r in b.items()}


def strategies(books) -> list[str]:
    return [k for k in books if not k.startswith(("random-", "informed-"))]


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


def confirmed(way: str, ranked: list, x: pd.DataFrame, good: set) -> list:
    """Of the ranked stocks, those that pass every check of this way."""
    z = x.reindex(ranked)
    ok = pd.Series(True, index=z.index)
    for k in ALSO[way]:
        ok &= CHECKS[k][1](z, good)
    return list(z.index[ok])


def decide(books: dict[str, T.Sleeve], x: pd.DataFrame, parts: pd.DataFrame | None, entry: str, daily: bool, weekly: bool, seed: int = 0, stamp: str = "", more: dict | None = None, memo: dict | None = None, log: dict | None = None) -> None:
    """`log`: gets the ranking of every bot, for the journal. Price bots with short trades decide every day, all the others once a week. `more`: what the ideas need (`gather`)."""
    ok = x[x["traded"] & (x["price"] >= T.MIN_PRICE) & (x["bars"] >= T.BARS - 3) & (x["atr"] > 0)]
    fund = ok.index.isin(list(T.FUNDS))
    funds, stocks = ok[fund], ok[~fund].sort_values("money", ascending=False).head(1000)
    atr = x["atr"].where(x["traded"]).to_dict()
    cost, price = cost_per_side(x["money"], T.TIERS).to_dict(), x["price"].to_dict()
    known, pool, memo = {}, list(stocks.index), {} if memo is None else memo
    if parts is not None and len(parts):                     # one list a week: the better half by the nine signals
        total = parts[parts.index.isin(stocks.index)].sum(axis=1)
        memo["good"] = sorted(total.index[total >= total.median()].tolist())
    good = set(memo.get("good", ()))
    for k, b in books.items():
        way, _, term = k.partition("-")
        if way in winners.BOTS or way in learners.RULES:
            continue                                         # once a year: `decide_year`
        if way in IDEAS:
            if more is not None:
                decide_idea(b, way, x, stocks, more, date.fromisoformat(entry), daily, weekly, stamp, memo, log)
            continue
        quick = way in ("random", "informed") and int(term) % 3 == 0 or term == "short" and way in WAYS and not WAYS[way][2] or way == "funds_dip"
        if not (weekly or quick and daily):
            continue
        keep = None
        if way in ("random", "informed"):
            rng = np.random.default_rng([int(term), seed])
            s = [pool[i] for i in rng.choice(len(pool), min(len(pool), 40), replace=False)]
            if way == "informed":
                memo.setdefault("draw", {})[k] = s           # the next in the draw replaces a stock that the news stops
        elif way in FUND_BOTS:
            _, names, _, how, _ = FUND_BOTS[way]
            f = funds[funds.index.isin(names)]
            f = f[f["above200"] & (f["year"] > 0) & (f["quarter"] > 0)]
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
            if "info" in ALSO[way] and not good:
                continue
            s = confirmed(way, s, stocks, good)
        b.maintain(lambda q: atr.get(q) if atr.get(q, 0) > 0 else None, keep)
        if log is not None:
            log[k] = list(s)
            log["all:" + way] = known.get(way, log[k])              # before the checks: this rank decides who leaves
        held = b.held()
        for q in [q for q in s[:T.POOL] if q not in held][: max(0, b.free_slots())]:
            b.orders.append(Order(q, entry, float(atr[q]), float(cost[q]), float(price[q]), stamp))


def decide_year(books: dict[str, T.Sleeve], x: pd.DataFrame, entry: str, stamp: str, memo: dict, log: dict | None = None) -> None:
    """The bots of winners.py: once a year, on the first night after the list of the old year was written."""
    day = date.fromisoformat(entry)
    if memo.get("winners") == entry[:4] or day.year - 1 not in winners.LISTS or "SPY" not in x.index:
        return
    for k in (k for k in winners.BOTS if k in books and k not in winners.MONTHLY + winners.PLANS):
        b, want = books[k], winners.wanted(k, day, bool(x["above200"]["SPY"]))
        for p in b.positions:
            if p.symbol not in want and not p.exit_reason:       # a stock that won again stays
                p.exit_reason = "rank"
        if log is not None:
            log[k] = log["all:" + k] = list(want)
        held, cost = b.held(), cost_per_side(x["money"], T.TIERS)
        for q in [q for q in want if q not in held]:
            if q not in x.index or not x["atr"][q] > 0:
                print(f"{k}: no prices for {q}")
                continue
            b.orders.append(Order(q, entry, float(x["atr"][q]), float(cost[q]), float(x["price"][q]), stamp))
    memo["winners"] = entry[:4]


def decide_month(books: dict[str, T.Sleeve], x: pd.DataFrame, entry: str, stamp: str, memo: dict, log: dict | None = None) -> None:
    """The bots of winners.MONTHLY: on the last night of a month out of what closed below its own 200-day average, and back into what is above."""
    day = date.fromisoformat(entry)
    if memo.get("winners_month") == entry[:7] or day.year - 1 not in winners.LISTS:
        return
    for k in (k for k in winners.MONTHLY if k in books):
        b, year = books[k], winners.wanted(k, day, True)
        want = [q for q in year if q in x.index and x["above200"][q] and x["atr"][q] > 0]
        for p in b.positions:                                # without a price tonight there is no reason to sell
            if p.symbol not in want and (p.symbol not in year or p.symbol in x.index) and not p.exit_reason:
                p.exit_reason = "average" if p.symbol in year else "rank"
        if log is not None:
            log[k], log["all:" + k] = want, year
        held, cost = b.held(), cost_per_side(x["money"], T.TIERS)
        for q in [q for q in want if q not in held]:
            b.orders.append(Order(q, entry, float(x["atr"][q]), float(cost[q]), float(x["price"][q]), stamp))
    memo["winners_month"] = entry[:7]


def decide_plans(books: dict[str, T.Sleeve], x: pd.DataFrame, entry: str, stamp: str, memo: dict, log: dict | None = None, scores: dict | None = None) -> None:
    """The bots of winners.PLANS and learners.RULES, once a month. What keeps its share is left to run; what changes it is sold and bought again at the same open. In January all start even."""
    day, done = date.fromisoformat(entry), memo.setdefault("plans", {})
    markets = memo.setdefault("markets", {})
    markets.setdefault(winners.quarters(day)[-1], bool(x["above200"]["SPY"]))       # the first night after the quarter, also when its list is late
    for k in (k for k in (*winners.PLANS, *learners.RULES) if k in books):
        learns, key = k in learners.RULES, learners.key(day) if k in learners.RULES else winners.key(k, day)
        old = done.get(k, {"key": "", "weights": {}})
        if key is None or key == old["key"]:
            continue
        if learns:
            years = memo.setdefault("learned", {}).setdefault(k, {})
            if entry[:4] not in years:
                if scores is None:
                    continue                                                        # the three years are not complete: it waits
                years[entry[:4]] = [[m if isinstance(m, str) else list(m), round(w, 4)] for m, w in learners.choose(learners.RULES[k], scores).items()]
            lists = {q for v in winners.quarters(day) for q in winners.three(v) or ()}
        b, (want, unknown), new_year, kept = books[k], learners.plan(years[entry[:4]], day, x, markets) if learns else winners.plan(k, day, x, markets), old["key"][:4] != entry[:4], {}
        for p in b.positions:
            w, was = want.get(p.symbol, 0.0), old["weights"].get(p.symbol, 0.0)
            if p.exit_reason:
                continue
            if p.symbol in unknown or w and not new_year and abs(w - was) <= winners.STEP:
                kept[p.symbol] = was
            else:
                p.exit_reason = "resize" if w else "market" if k == "top3_bear" and ("IEF" in want or p.symbol == "IEF") else "average" if (p.symbol in lists and not x["above200"][p.symbol] if learns else p.symbol in dict(winners.listed(k, day, markets))) else "rank"
        cost = cost_per_side(x["money"], T.TIERS)
        for q, w in want.items():
            if q not in kept and q in x.index and x["atr"][q] > 0:
                b.orders.append(Order(q, entry, float(x["atr"][q]), float(cost[q]), float(x["price"][q]), stamp, round(w, 4)))
                kept[q] = round(w, 4)
        if log is not None:
            log[k] = log["all:" + k] = list(want)
        done[k] = {"key": key, "weights": kept}


def join(s: dict, folder: Path) -> list[str]:
    """Bots that were added after the start: until now each held only the index, so it begins with the same sum."""
    new = {k: T.Sleeve(k, s["spy"], b.rules) for k, b in new_books().items() if k not in s["books"]}
    if new:
        s["books"] |= new
        s["joined"] = s.get("joined", {}) | {k: s["last_session"] for k in new}
        f = folder / "equity.csv"
        if f.exists():
            e = pd.read_csv(f)
            e.assign(**{k: e["SPY"] for k in new}).to_csv(f, index=False)
    return list(new)


def decide_idea(b: T.Sleeve, name: str, x: pd.DataFrame, stocks: pd.DataFrame, more: dict, entry: date, daily: bool, weekly: bool, stamp: str, memo: dict, log: dict | None = None) -> None:
    """One bot of protocol 25. `more`: closes and funds always; stocks and young in the weekly round; season and statements when they came."""
    table, keep = x, None
    atr = lambda q: float(table["atr"].get(q, 0)) if table["atr"].get(q, 0) > 0 and table["traded"].get(q) else None
    if name in N.PLANS:
        if not (weekly or daily and N.PLANS[name][1]) or more.get("closes") is None:
            return
        table = more["funds"]
        b.maintain(atr)
        want = N.plan(name, more["closes"], entry, {p.symbol for p in b.positions if not p.exit_reason} | {o.symbol for o in b.orders})
        for p in b.positions:
            if p.symbol not in want and not p.exit_reason:
                p.exit_reason = "rank"
    else:
        once = {"season": str(entry)[:7], "january": str(entry.year)}.get(name)
        if once:
            right = entry.day <= 10 if name == "season" else entry.month == 12 and entry.day >= 20
            if memo.get(name) == once or not right or not (daily or weekly) or name == "season" and more.get("season") is None:
                if daily or weekly:
                    b.maintain(atr)
                return
            memo[name] = once
        elif not weekly:
            if daily and name == "payday":
                b.maintain(atr)
            return
        if name == "newcomers":
            table = pd.concat([x, more["young"][~more["young"].index.isin(x.index)]])
        z = more["young"] if name == "newcomers" else stocks if once else stocks.join(more["stocks"].drop(columns=[k for k in more["stocks"] if k in stocks]))
        if name in N.NEEDS_STATEMENTS:
            if more.get("statements") is None:
                return
            z = z.join(more["statements"])
        if "info" in ALSO[name] and not memo.get("good"):
            memo.pop(name, None)                             # the information did not come yet: the monthly and yearly bots try again tomorrow
            return
        order_ = list(N.score(name, z, more["closes"], more.get("season")).index)
        want = confirmed(name, order_, z, set(memo.get("good", ())))
        keep = set(want[: b.rules.slots]) if name == "season" else set(order_[: N.KEEP[name]]) if name in N.KEEP and order_ else None
        b.maintain(atr, keep)
        want = want[: T.POOL]
    if log is not None:
        log[b.name] = list(want)
        log["all:" + name] = list(want) if name in N.PLANS else order_
    held, cost = b.held(), cost_per_side(table["money"], T.TIERS)
    for q in [q for q in want if q not in held and atr(q)][: max(0, b.free_slots())]:
        b.orders.append(Order(q, str(entry), atr(q), float(cost[q]), float(table["price"][q]), stamp))


def young(x: pd.DataFrame) -> pd.DataFrame:
    """Stocks that trade for 60 to 249 sessions, with the volume of the 1000 most traded ones."""
    stock = x[~x.index.isin(list(T.FUNDS)) & x["traded"] & (x["price"] >= T.MIN_PRICE) & (x["atr"] > 0)]
    old = stock[stock["bars"] >= T.BARS - 3]["money"].nlargest(1000)
    return stock[stock["bars"].between(60, 249) & (stock["money"] >= old.min())]


# ---------------------------------------------------------------------- the nightly round
def gather(market: dict, funds, vix: pd.Series | None, weekly: bool, folder: Path, write: bool, memo: dict) -> dict:
    """Everything the ideas need tonight. What did not come is None, and its bots wait."""
    last, entry, panel, x = market["last"], date.fromisoformat(market["entry"]), market["panel"], market["picture"]
    out = {"funds": T.picture(funds), "closes": None, "season": None, "statements": None}
    c = (funds["close"] * funds["factor"])[list(N.FUNDS)]
    spy = market["spy"]
    if vix is not None and str(vix.index[-1].date()) == str(last) and c.iloc[-1].notna().all():
        out["closes"] = c.assign(SPY=(spy["close"] * spy["factor"]).reindex(c.index), **{N.VIX: vix.reindex(c.index)})
    if entry.day <= 10 and memo.get("season") != str(entry)[:7]:
        ok = x[~x.index.isin(list(T.FUNDS)) & x["traded"] & (x["price"] >= T.MIN_PRICE) & (x["bars"] >= T.BARS - 3)]
        s = N.download_season(list(ok["money"].nlargest(500).index), entry, folder, write)
        out["season"] = s if len(s) > 200 else None
    if weekly:
        f = panel["factor"]
        out["stocks"], out["young"] = N.measure(panel["open"] * f, panel["close"] * f, panel["dividend"], panel["split"]), young(x)
        try:
            q = N.download_statements(last)
            out["statements"] = N.statements(q, last) if len(q) > 20000 else None
        except ConnectionError as e:
            print(e)
    return out


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    s["books"] = {b["name"]: T.Sleeve.from_dict(b) for b in s["books"]}
    return s


def run(market: dict, folder: Path = STATE, write: bool = True) -> dict:
    """`market`: what trader.run has downloaded: last, entry, panel, spy, picture, parts, stamp, on_time."""
    last, panel = market["last"], market["panel"]
    folder.mkdir(parents=True, exist_ok=True)
    s = load(folder / "state.json") or {"started": str(last), "first": market["entry"], "last_session": str(last), "spy": CAPITAL, "daily": None, "weekly": None, "trades": {}, "memo": {}, "books": new_books()}
    if write:
        join(s, folder)
    log, every, leaving, more = {}, [], {(k, p.symbol) for k, b in s["books"].items() for p in b.positions if p.exit_reason}, None
    books, m, rows, closed = s["books"], T.from_first_open(T.moves(market["spy"]), s.get("first")), [], []
    others = set().union(*(b.held() for b in books.values())) - set(panel.symbols) - set(N.FUNDS)      # stocks that are no longer among the most traded
    funds, _, failed = load_panel(list(N.FUNDS) + sorted(others), str((pd.Timestamp(last) - timedelta(days=1200)).date()), str(last), 8)
    if failed or set(N.FUNDS) - set(funds.symbols):
        raise ConnectionError(f"the league waits for the next run, no prices for {failed or set(N.FUNDS) - set(funds.symbols)}")
    bar = lambda q, t: panel.bar(q, t) if q in known else funds.bar(q, t)
    known = set(panel.symbols)
    for t in panel.sessions[panel.sessions > s["last_session"]]:
        for k, b in books.items():
            for c in b.session(str(t.date()), lambda q: bar(q, t), dict(m.loc[t])):
                n = s["trades"].setdefault(k, [0, 0, 0.0])
                n[0], n[1], n[2] = n[0] + 1, n[1] + (c["return_pct"] > 0), round(n[2] + c["return_pct"], 3)
                if not k.startswith("informed-"):
                    every.append(c)
                if not k.startswith(("random-", "informed-")):
                    closed.append(c)
        s["spy"] *= m.loc[t].prod()
        s["last_session"] = str(t.date())
        rows.append({"date": str(t.date()), "SPY": round(s["spy"], 1)} | {k: round(b.equity, 1) for k, b in books.items()})
    weekly = due(s, last)
    daily = market["on_time"] and s["daily"] != str(last)
    if weekly and (market["parts"] is None or market["parts"].empty):
        weekly = False                                       # the information did not come: every weekly bot waits together
    if market["on_time"]:
        decide_year(books, market["picture"], market["entry"], market["stamp"], s["memo"], log)
        decide_month(books, market["picture"], market["entry"], market["stamp"], s["memo"], log)
        opens = date.fromisoformat(market["entry"])
        if any((learners.key(opens) if k in learners.RULES else winners.key(k, opens)) not in (None, s["memo"].get("plans", {}).get(k, {}).get("key")) for k in (*winners.PLANS, *learners.RULES)):
            both = pd.concat([market["picture"], T.picture(funds)])      # with the bond and gold funds
            decide_plans(books, both[~both.index.duplicated()], market["entry"], market["stamp"], s["memo"], log, learners.scores(folder, rows, opens.year))
    s["note"] = winners.warning(s["memo"], date.fromisoformat(market["entry"]))
    if daily or weekly:
        vix = fetch(N.VIX, str(last - timedelta(days=30)), str(last))
        more = gather(market, funds, None if vix is None else vix["close"], weekly, folder, write, s["memo"])
        decide(books, market["picture"], market["parts"], market["entry"], daily, weekly, int(str(last).replace("-", "")), market["stamp"], more, s["memo"], log)
        s["daily"], s["weekly"] = str(last) if daily else s["daily"], str(last) if weekly else s["weekly"]
    market["league"] = {"state": s, "log": log, "trades": every, "leaving": leaving, "more": more, "funds": funds}
    if write:
        T.append_csv(folder / "equity.csv", rows)
        T.append_csv(folder / "trades.csv", closed)
        save(s, folder)
        (folder / "REPORT.md").write_text(render(s, folder))
    return s


def save(s: dict, folder: Path) -> None:
    (folder / "state.json").write_text(json.dumps(s | {"books": [compact(b.to_dict()) for b in s["books"].values()]}, separators=(",", ":")))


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
    L = [f"# הליגה: {len(strategies(s['books']))} בוטים על הנייר", "", f"לכל בוט {CAPITAL:,.0f}$ ואסטרטגיה אחרת. 35 בוטים נוספים בוחרים באקראי, כדי לדעת כמה טוב נראה המזל, ולכל אחד מהם תאום שמגריל אותן מניות ומקבל גם חדשות. התחילה בפתיחה של {s.get('first', s['started'])}. הכללים בפרוטוקולים 24-27 ו-31, ב-[`PROTOCOL.md`](../../PROTOCOL.md).", ""]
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
        return "**הליגה:** 89 הבוטים מתחילים ביום המסחר הבא."
    q = table(pd.read_csv(folder / "equity.csv", index_col="date"))
    mine, luck = q.loc[[k for k in q.index if k in strategies(s["books"])]], q.loc[[k for k in q.index if k.startswith("random-")]]
    best = ", ".join(f"{label(k)} {T.pct(z.total, 1)}" for k, z in mine.head(3).iterrows())
    return f"**הליגה, מההתחלה:** {best}. S&P 500 {T.pct(q.total['SPY'], 1)}, האקראי הטוב {T.pct(luck.total.max(), 1)}. {(mine.gap > 0).sum()} מ-{len(mine)} בוטים לפני המדד. אחרון: {label(mine.index[-1])} {T.pct(mine.total.iloc[-1], 1)}." + (f"\n\n**{s['note']}**" if s.get("note") else "")


if __name__ == "__main__":
    state = load(STATE / "state.json")
    if state is None:
        sys.exit("the league has not started")
    (STATE / "REPORT.md").write_text(render(state, STATE))
    print(today(state))
