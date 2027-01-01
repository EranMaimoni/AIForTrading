"""Why every trade was opened and why it was closed, written on the night of the decision, for later analysis.

    python -m bot.journal              how many trades are explained, and what is missing
    python -m bot.journal table FILE   one row per closed trade: both reasons, the result, and every number known at the purchase

state/journal/
    buys.csv     bot, symbol, the close at which it was decided, place in the bot's ranking, the reason in words.
                 written: live = on the night itself; rebuilt = computed again later from the same day's data
    exits.csv    a position marked for sale at a decision (rank or time), before it is sold
    sells.csv    a closed trade: the reason in words, levels, result, the index in the same days, best and worst moment
    facts.csv    the numbers of a stock at the close of a decision: one row for all the bots that used it
    market.csv   the state of the market on that day
Covered: the main bot, the 89 strategies, and random-NN as the yardstick. Their twins differ only by news (state/news).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import ideas as N
from . import league as G
from . import trader as T
from . import learners, winners
from .company import SIGNALS

STATE = T.ROOT / "state" / "journal"
BUYS = ("bot", "symbol", "at", "entry", "place", "of", "written", "why")
EXITS = ("bot", "symbol", "at", "reason", "place", "of")
SELLS = ("bot", "symbol", "entry", "exit", "reason", "why", "entry_price", "exit_price", "stop", "target", "high_close", "sessions", "pnl", "return_pct", "spy_pct", "best_pct", "worst_pct")
NUMBERS = ("price", "money", "atr_pct", "day", "ret5", "ret63", "year", "over200", "peak", "week", "quarter", "rsi2", "volume1", "volume10", "vol", "top20", "top60", "bars",
           "company", *SIGNALS, "night", "still", "updays", "raise", "yield", "shares", "turned", "season")
FACTS = ("at", "symbol", *NUMBERS)
MARKET = ("at", "spy_ret5", "spy_ret63", "spy_over50", "spy_over100", "spy_over200", "spy_peak", "vix", "credit", "bills")

p0, p1 = lambda v: f"{100 * v:+.0f}%", lambda v: f"{100 * v:+.1f}%"
share = lambda v: f"{v:.0f} מתוך 100"
# number: how it is said
SAY = {
    "day": lambda v: f"{p1(v)} ביום", "ret5": lambda v: f"{p1(v)} ב-5 ימים", "ret63": lambda v: f"{p0(v)} ב-3 חודשים", "year": lambda v: f"{p0(v)} בשנה (בלי החודש האחרון)",
    "week": lambda v: f"תנועת השבוע {v:+.1f} ביחס לתנודתיות הרגילה", "quarter": lambda v: f"חוזק של 3 חודשים {v:+.1f} ביחס לתנודתיות", "over200": lambda v: f"{p0(v)} מממוצע 200 יום", "peak": lambda v: f"{p0(v)} מהשיא השנתי",
    "volume1": lambda v: f"מחזור ביום פי {v:.1f} מהרגיל", "volume10": lambda v: f"מחזור ב-10 ימים פי {v:.1f} מהרגיל", "vol": lambda v: f"תנודתיות {100 * v:.0f}% לשנה", "money": lambda v: f"מסחר של {v:,.0f} מיליון דולר ביום",
    "company": lambda v: f"ציון המידע על החברה {share(v)}", "rank": lambda v: f"דירוג האנליסטים {share(v)}", "rev4": lambda v: f"שינוי בתחזיות הרווח בחודש {share(v)}", "rev12": lambda v: f"שינוי בתחזיות הרווח ברבעון {share(v)}",
    "recent": lambda v: f"האומדן האחרון {share(v)}", "sales12": lambda v: f"שינוי בתחזיות ההכנסות {share(v)}", "surprise": lambda v: f"הפתעה בדוח {share(v)}", "reaction": lambda v: f"תגובה לדוח {share(v)}", "soon": lambda v: f"דוח מתקרב {share(v)}",
    "cheapvol": lambda v: f"אופציות זולות {share(v)}", "night": lambda v: f"עקביות העלייה בלילה {v:+.2f}", "still": lambda v: f"תזוזה ב-10 ימים {v:.2f} מהרגיל", "updays": lambda v: f"ימי עלייה פחות ימי ירידה {p0(v)}", "raise": lambda v: f"הדיבידנד הועלה ב-{100 * v:.0f}%",
    "yield": lambda v: f"תשואת דיבידנד {100 * v:.1f}%", "shares": lambda v: f"מספר המניות {p1(v)} בשנה", "turned": lambda v: f"רווח של {100 * v:.0f}% מהמכירות אחרי שנה של הפסד", "season": lambda v: f"{p1(v)} מול השאר באותו חודש בעבר", "bars": lambda v: f"{v:.0f} ימי מסחר בבורסה",
}
SAY_MARKET = {"spy_over50": lambda v: f"המדד {p1(v)} מממוצע 50", "spy_over100": lambda v: f"המדד {p1(v)} מממוצע 100", "spy_over200": lambda v: f"המדד {p1(v)} מממוצע 200", "spy_peak": lambda v: f"המדד {p1(v)} מהשיא",
              "vix": lambda v: f"מדד הפחד {v:.1f}", "credit": lambda v: f"שוק האשראי {p1(v)} מול הממוצע שלו"}
# what every way of choosing really looks at
LOOKS = {
    "short": ("week", "ret5", "over200", "company"), "medium": ("quarter", "ret63", "company"), "long": ("company", *SIGNALS),
    "dip": ("week", "ret5", "over200"), "burst": ("day", "volume1"), "trend": ("year", "over200", "peak"), "volume": ("volume10", "peak"), "strength": ("quarter", "ret63"), "year": ("year",), "calm": ("vol",), "fallen": ("peak", "ret5"),
    "company": ("company", *SIGNALS), "analysts": ("rank", "rev4", "rev12", "recent", "sales12"), "report": ("surprise", "reaction"), "soon": ("soon", "company"), "options": ("cheapvol",),
    "company_trend": ("company", "year", "over200", "peak"), "company_dip": ("company", "week", "ret5", "over200"),
    "sectors": ("quarter", "ret63", "over200", "year"), "indexes": ("quarter", "ret63", "over200", "year"), "crypto": ("quarter", "ret63", "over200", "year"), "funds": ("quarter", "ret63", "over200", "year"), "funds_dip": ("week", "ret5", "over200", "ret63"),
    "turn": ("spy_over200", "credit"), "summer": ("spy_over100", "credit"), "fomc": ("vix", "spy_over200"), "fear": ("vix", "spy_peak"), "credit": ("credit", "spy_over50"), "mix": ("over200", "ret63"), "goods": ("year", "over200", "ret63"), "countries": ("over200", "ret63"),
    "switch": ("vix", "spy_over200", "quarter", "week", "vol"), "buyback": ("shares",), "turnaround": ("turned",), "raise": ("raise",), "payday": ("yield",), "season": ("season",), "overnight": ("night",),
    "gather": ("volume10", "still"), "january": ("year",), "newcomers": ("bars", "quarter", "ret63"), "giants": ("money",), "quiet": ("updays", "year"),
}
CHECK_LOOKS = {"above": "over200", "up3": "ret63", "week": "ret5", "volume": "volume10", "info": "company"}


# ---------------------------------------------------------------------- the numbers
def facts(symbols, last, panels, pictures, parts: pd.DataFrame | None, more: dict | None) -> pd.DataFrame:
    """[stock x NUMBERS] at the close of `last`. Later panels and pictures fill what the first ones lack."""
    symbols = sorted(symbols)
    x = pd.concat([p[~p.index.duplicated()] for p in pictures])
    x = x[~x.index.duplicated()].reindex(symbols)
    out = pd.DataFrame(index=symbols, columns=list(NUMBERS), dtype=float)
    for k in ("price", "day", "year", "week", "quarter", "rsi2", "volume1", "volume10", "top20", "top60", "bars"):
        out[k] = pd.to_numeric(x[k], errors="coerce").astype(float)
    out["money"], out["atr_pct"], out["vol"] = x["money"] / 1e6, 100 * x["atr"] / x["price"], -x["calm"] * 252 ** 0.5
    out["over200"], out["peak"] = x["over200"] - 1, x["peak"] - 1
    for p in reversed(panels):
        mine = [q for q in symbols if q in set(p.symbols)]
        c = (p["close"] * p["factor"])[mine].ffill()
        c = c[c.index <= pd.Timestamp(last)]
        for k, n in (("ret5", 6), ("ret63", 64)):
            if len(c) >= n:
                out.loc[mine, k] = c.iloc[-1] / c.iloc[-n] - 1
    if parts is not None and len(parts):
        place = lambda s: (100 * s.rank(pct=True)).round().reindex(symbols)
        out["company"] = place(parts.sum(axis=1))
        for k in SIGNALS:
            out[k] = place(parts[k])
    for name, keys in (("stocks", ("night", "still", "updays", "raise")), ("statements", ("shares", "turned"))):
        z = (more or {}).get(name)
        if z is not None:
            for k in keys:
                out[k] = pd.to_numeric(z[k].reindex(symbols), errors="coerce")
            if name == "stocks":
                out["yield"] = z["paid"].reindex(symbols) / out["price"]
    if more and more.get("season") is not None:
        out["season"] = more["season"].reindex(symbols)
    return out


def market_facts(spy: pd.DataFrame, closes: pd.DataFrame | None, bills) -> dict:
    c = (spy["close"] * spy["factor"]).dropna()
    over = lambda n: float(c.iloc[-1] / c.tail(n).mean() - 1)
    out = {"spy_ret5": float(c.iloc[-1] / c.iloc[-6] - 1), "spy_ret63": float(c.iloc[-1] / c.iloc[-64] - 1) if len(c) > 63 else np.nan, "spy_over50": over(50), "spy_over100": over(100), "spy_over200": over(200), "spy_peak": float(c.iloc[-1] / c.tail(252).max() - 1), "bills": bills}
    if closes is not None:
        ratio = (closes["HYG"] / closes["IEF"]).ffill()
        out |= {"vix": float(closes[N.VIX].ffill().iloc[-1]), "credit": float(ratio.iloc[-1] / ratio.tail(100).mean() - 1)}
    return out


# ---------------------------------------------------------------------- the words
def label(bot: str) -> str:
    return T.SLEEVES[bot]["label"] if bot in T.SLEEVES else G.label(bot)


def why_buy(bot: str, symbol: str, place, of, f: dict, m: dict, learned: dict | None = None) -> str:
    way = bot.partition("-")[0]
    if bot in learners.RULES:
        year, chosen = max((learned or {}).get(bot, {}).items(), default=("", []))
        found = [f"מקום {list(v).index(symbol) + 1} ברשימה של {q}, {v[symbol]:+.0f}% בשנה" for q, v in [*((f"סוף {y}", v) for y, v in sorted(winners.LISTS.items(), reverse=True)), *sorted(winners.QUARTERS.items(), reverse=True)] if symbol in list(v)[:3]]
        return ("עשר השיטות, בלי לבחור" if bot == "learn_none" else f"הבחירה ל-{year} לפי 3 שנים: {learners.words(chosen, G.label)}") + (f". {found[0]}" if found else ". קרן שהשיטה מחזיקה")
    if way == "random":
        return "הגרלה" + (f", מקום {place}" if place else "")
    if bot in winners.PLANS and symbol in ("IEF", "GLD"):
        return "השוק מתחת לממוצע 200 יום: כל הכסף באג\"ח ממשלתי" if bot == "top3_bear" else "רבע מהתיק, כדי שהתיק לא ייפול יחד עם המניות"
    if bot in winners.FOUR and not any(symbol in list(v)[:3] for v in winners.LISTS.values()):
        quarter, gain = next(((q, v[symbol]) for q, v in sorted(winners.QUARTERS.items(), reverse=True) if symbol in v), (None, 0))
        return f"אחת משלוש הטובות ב-S&P 500 ב-12 החודשים עד {quarter}: {gain:+.0f}%, והיא מעל ממוצע 200 יום של עצמה"
    if bot in winners.BOTS:
        year, gains = next(((y, v) for y, v in sorted(winners.LISTS.items(), reverse=True) if symbol in v), (None, {}))
        return f"מקום {place} ב-S&P 500 בשנת {year}: {gains[symbol]:+.0f}% בשנה" + (", והיא מעל ממוצע 200 יום של עצמה" if bot in winners.MONTHLY + winners.PLANS else "") if year else f"מקום {place} ברשימת השנה"
    if bot == "medium" and symbol in T.FUNDS:
        head, keys = "המקום השמור לקרן: החזקה מבין הקרנות שמעל ממוצע 200 יום", ("quarter", "ret63", "over200")
    else:
        head = {"turn": "סביב תחילת החודש", "summer": "חודשי הקיץ, והשוק נחלש", "fomc": "לפני החלטת ריבית", "fear": "פחד גבוה שמתחיל לרדת", "credit": "לחץ בשוק האשראי"}.get(way) or (f"מקום {place} מתוך {of}" if place else "")
        keys = [*LOOKS[way], *(CHECK_LOOKS[k] for k in G.ALSO.get(way, ()))]
    known = lambda d, k: d.get(k) is not None and np.isfinite(d[k])
    if set(SIGNALS) <= set(keys):                            # all nine are in facts.csv; in words only what pulled most
        have = sorted((k for k in SIGNALS if known(f, k)), key=lambda k: -f[k])
        keys = [k for k in keys if k not in SIGNALS or k in have[:3]]
    said = [SAY[k](f[k]) for k in dict.fromkeys(keys) if k in SAY and known(f, k)] + [SAY_MARKET[k](m[k]) for k in keys if k in SAY_MARKET and known(m, k)]
    return ". ".join(x for x in (head, ", ".join(said)) if x)


def why_sell(t: dict, place=None, of=None) -> str:
    bot, way, entry, price = t["book"], t["book"].partition("-")[0], float(t["entry_price"]), float(t["exit_price"])
    from_buy = lambda v: f"{100 * (v / entry - 1):+.1f}% מהקנייה"
    if t["reason"] == "stop":
        raised = f", אחרי שעלה עם המחיר מסגירה גבוהה של {t['high_close']:.2f}" if t.get("raised") else ""
        gap = f". נפתחה ב-{price:.2f}, כבר מתחת לסטופ" if price < t["stop"] * 0.9999 else ""
        return f"ירדה לסטופ {t['stop']:.2f} ({from_buy(t['stop'])}){raised}{gap}"
    if t["reason"] == "target":
        return f"הגיעה ליעד {t['target']:.2f} ({from_buy(t['target'])})" + (f". נפתחה ב-{price:.2f}, מעל היעד" if price > t["target"] * 1.0001 else "")
    if t["reason"] == "time":
        return f"נגמר הזמן: {t['sessions']} ימי מסחר, בלי סטופ ובלי יעד"
    if t["reason"] == "delisted":
        return "הפסיקה להיסחר"
    if t["reason"] == "resize":
        return "החלק שלה בתיק השתנה: נמכרה ונקנתה מחדש בגודל החדש, באותה פתיחה"
    if t["reason"] == "market":
        return "S&P 500 חזר מעל ממוצע 200 יום, והכסף חוזר למניות" if t["symbol"] == "IEF" else "S&P 500 סגר את החודש מתחת לממוצע 200 יום, והכול עובר לאג\"ח"
    if t["reason"] == "average":
        return "סגרה את החודש מתחת לממוצע 200 יום של עצמה. אם תחזור מעליו בסוף חודש, תיקנה שוב"
    if bot in learners.RULES:
        return "הבחירה, הרשימה או מצב השוק השתנו, והיא כבר לא חלק מהשילוב"
    if bot in winners.BOTS:
        return "נגמרה השנה, והיא לא ברשימה החדשה"
    if way in N.PLANS:
        return "התנאים של הבוט כבר לא מתקיימים"
    if way == "season":
        return "החודש החזק שלה נגמר, והיא לא נבחרה לחודש הבא"
    keep = N.KEEP.get(way, T.KEEP)
    return f"יצאה מ-{keep} הראשונות בדירוג" + (f": ירדה למקום {place:.0f} מתוך {of:.0f}" if place and np.isfinite(place) else ": כבר לא עומדת בתנאים")


# ---------------------------------------------------------------------- writing
def read(name: str, folder: Path = STATE) -> pd.DataFrame:
    f = folder / f"{name}.csv"
    columns = {"buys": BUYS, "exits": EXITS, "sells": SELLS, "facts": FACTS, "market": MARKET}[name]
    return pd.read_csv(f, keep_default_na=False, na_values=[""], dtype={"symbol": str, "bot": str}) if f.exists() else pd.DataFrame(columns=columns)


def add(name: str, rows: list[dict], columns: tuple, key: tuple, folder: Path) -> int:
    """Append the rows whose key is not in the file yet, so a second run of the same night changes nothing."""
    old = read(name, folder)
    seen = set(map(tuple, old[list(key)].astype(str).to_numpy()))
    new = []
    for r in rows:
        k = tuple(str(r[c]) for c in key)
        if k not in seen:
            seen.add(k)
            new.append({c: (None if isinstance(r.get(c), float) and not np.isfinite(r[c]) else float(f"{r[c]:.5g}") if isinstance(r.get(c), float) else r.get(c)) for c in columns})
    T.append_csv(folder / f"{name}.csv", new)
    return len(new)


def follow(t: dict, panels, spy: pd.DataFrame) -> dict:
    """The index in the days of the trade, and the best and worst moment from the purchase to the sale."""
    a, out = spy["factor"], {"spy_pct": np.nan, "best_pct": np.nan, "worst_pct": np.nan}
    if pd.Timestamp(t["entry"]) in spy.index and pd.Timestamp(t["exit"]) in spy.index:
        i, j = pd.Timestamp(t["entry"]), pd.Timestamp(t["exit"])
        at_open = t["reason"] not in ("stop", "target")
        out["spy_pct"] = 100 * (spy["open" if at_open else "close"][j] * a[j] / (spy["open"][i] * a[i]) - 1)
    p = next((p for p in panels if t["symbol"] in set(p.symbols)), None)
    if p is not None:
        f = p["factor"][t["symbol"]]
        b = pd.DataFrame({k: p[k][t["symbol"]] * f for k in ("open", "high", "low")}).loc[t["entry"]:t["exit"]].dropna()
        if len(b) and str(b.index[0].date()) == t["entry"]:
            first, end, before = b["open"].iloc[0], float(t["return_pct"]), b.iloc[:-1]
            out["best_pct"] = max(end, 100 * (before["high"].max() / first - 1)) if len(before) else end
            out["worst_pct"] = min(end, 100 * (before["low"].min() / first - 1)) if len(before) else end
    return out


def write(r: dict, folder: Path = STATE) -> str:
    """`r`: what trader.run returned, with market["league"] from league.run. One call a night, after both were saved."""
    mk = r["market"]
    lg, last, entry = mk.get("league") or {}, str(mk["last"]), mk["entry"]
    books = dict(r["state"]["books"]) | {k: b for k, b in (lg["state"]["books"] if lg else {}).items() if not k.startswith("informed-")}
    log, more = r["log"] | lg.get("log", {}), lg.get("more")
    panels = [mk["panel"], *([lg["funds"]] if lg else [])]
    place = lambda ranking, q: (ranking.index(q) + 1, len(ranking)) if ranking and q in ranking else (None, len(ranking) if ranking else None)

    def ranking(bot, leaving=False):
        return list(log.get("all:" + bot.partition("-")[0]) or []) if leaving and bot not in T.SLEEVES else list(log.get(bot) or [])

    orders = [(k, o) for k, b in books.items() for o in b.orders if o.session == entry and o.decided_at == mk["stamp"]]
    marked = [(k, p) for k, b in books.items() for p in b.positions if p.exit_reason and (k, p.symbol) not in r["leaving"] | lg.get("leaving", set())]
    done = [t for t in r["trades"] + lg.get("trades", []) if not t["book"].startswith("informed-")]
    want = {o.symbol for _, o in orders} | {p.symbol for _, p in marked} | {t["symbol"] for t in done}
    pictures = [mk["picture"], *([more["funds"]] if more else []), *([more["young"]] if more and more.get("young") is not None else [])]
    f = facts(want, last, panels, pictures, mk["parts"], more) if want else pd.DataFrame(columns=list(NUMBERS))
    m = market_facts(mk["spy"], more["closes"] if more else None, r["state"].get("bills"))
    if mk["parts"] is None and len(f):                       # between the weekly downloads: the last percentile that was known
        old = read("facts", folder).dropna(subset=["company"]).drop_duplicates("symbol", keep="last").set_index("symbol")
        for k in ("company", *SIGNALS):
            f[k] = old[k].reindex(f.index)
    buys, learned = [], lg["state"]["memo"].get("learned") if lg else None
    for k, o in orders:
        n, of = place(ranking(k), o.symbol)
        buys.append({"bot": k, "symbol": o.symbol, "at": last, "entry": entry, "place": n, "of": of, "written": r.get("written", "live"), "why": why_buy(k, o.symbol, n, of, f.loc[o.symbol].to_dict(), m, learned)})
    exits = [dict(zip(EXITS, (k, p.symbol, last, p.exit_reason, *place(ranking(k, True), p.symbol)))) for k, p in marked]
    before, sells = read("exits", folder), []
    first = table_of_atr(folder)
    for t in done:
        e = before[(before["bot"] == t["book"]) & (before["symbol"] == t["symbol"]) & (before["at"] < t["exit"]) & (before["at"] >= t["entry"])]
        n, of = (e[["place", "of"]].astype(float).iloc[-1]) if len(e) and t["reason"] == "rank" else (None, None)
        atr = first.get((t["book"], t["symbol"], t["entry"]))
        t = t | {"raised": bool(atr) and t["stop"] > t["entry_price"] - books[t["book"]].rules.stop_atr * atr * 0.999}
        sells.append(t | {"bot": t["book"], "why": why_sell(t, n, of)} | follow(t, panels, mk["spy"]))
    folder.mkdir(parents=True, exist_ok=True)
    add("facts", [{"at": last, "symbol": q} | f.loc[q].to_dict() for q in f.index], FACTS, ("at", "symbol"), folder)
    add("market", [{"at": last} | m], MARKET, ("at",), folder)
    a = add("buys", buys, BUYS, ("bot", "symbol", "entry"), folder)
    add("exits", exits, EXITS, ("bot", "symbol", "at"), folder)
    b = add("sells", sells, SELLS, ("bot", "symbol", "entry", "exit"), folder)
    return f"{a} purchases and {b} sales explained" + ("; " + missing(books, folder) if missing(books, folder) else "")


def table_of_atr(folder: Path) -> dict:
    """(bot, symbol, entry) -> the average daily range in dollars when it was bought; tells whether a stop has moved since."""
    x = read("buys", folder).merge(read("facts", folder)[["at", "symbol", "price", "atr_pct"]], on=["at", "symbol"])
    return {(b, q, e): p * a / 100 for b, q, e, p, a in zip(x["bot"], x["symbol"], x["entry"], x["price"], x["atr_pct"]) if p * a > 0}


def missing(books: dict, folder: Path = STATE) -> str:
    """Positions and waiting orders without a written reason."""
    known = set(map(tuple, read("buys", folder)[["bot", "symbol", "entry"]].to_numpy()))
    have = [(k, p.symbol, p.entry_session) for k, b in books.items() for p in b.positions] + [(k, o.symbol, o.session) for k, b in books.items() for o in b.orders]
    bad = [x for x in have if x not in known and not x[0].startswith("informed-")]
    return f"NO REASON for {len(bad)}: " + " ".join(f"{k}:{q}" for k, q, _ in bad[:8]) if bad else ""


def reasons(folder: Path = STATE) -> tuple[dict, dict]:
    """(bot, symbol, entry) -> why it was bought; (bot, symbol, entry) -> why it was sold."""
    b, s = read("buys", folder), read("sells", folder)
    key = lambda d: zip(d["bot"], d["symbol"], d["entry"])
    return dict(zip(key(b), b["why"])), dict(zip(key(s), s["why"]))


def table(folder: Path = STATE) -> pd.DataFrame:
    """One row per closed trade with everything that was known when it was bought."""
    s, b, f, m = (read(k, folder) for k in ("sells", "buys", "facts", "market"))
    x = s.rename(columns={"why": "why_sold"}).merge(b.rename(columns={"why": "why_bought"}), on=["bot", "symbol", "entry"], how="left")
    return x.merge(f, on=["at", "symbol"], how="left").merge(m, on="at", how="left")


def main(argv: list[str]) -> int:
    if argv[:1] == ["table"]:
        x = table()
        x.to_csv(argv[1], index=False)
        print(len(x), "closed trades in", argv[1])
        return 0
    books = T.load(T.STATE / "state.json")["books"] | G.load(G.STATE / "state.json")["books"]
    print(len(read("buys")), "purchases and", len(read("sells")), "sales explained;", missing(books) or "nothing is missing")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
