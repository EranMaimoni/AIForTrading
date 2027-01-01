"""A new paper bot every week, made from a week of research about one change in the world (protocol 33).

    python -m bot.weekly knowledge             everything that was recorded so far, and what the research of this week still needs
    python -m bot.weekly research FILE.json    keeps the findings of one night: stage, subject, found, next, sources
    python -m bot.weekly add FILE.json         checks the definition and the research behind it, and locks it; the next `python -m bot.trader run` starts the bot
    python -m bot.weekly change FILE.json      a running bot follows the research: bot, action (add, drop or close), symbol, why, source
    python -m bot.weekly report           writes state/weekly/REPORT.md again

Every bot has a twin with the same rule and, for every stock, the unrelated stock that looked most like it on the first day: the
same trading volume, volatility, quarter and year. The bot against its twin is the worth of the idea itself.
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from . import lessons, metrics
from . import trader as T
from .broker import Order, Rules
from .indicators import cost_per_side
from .prices import load_panel
from .run import append_csv, last_complete_session, next_open, week_of

STATE = T.ROOT / "state" / "weekly"
CAPITAL, LEAST_MONEY, LEAST_PRICE = T.CAPITAL, 20e6, 5.0
STOCKS, MONTHS, GAP_DAYS, OVERLAP = (5, 10), (3, 12), 6, 0.5
TEXT = ("name", "trend", "idea", "against", "breaks")
MENU = [k for k in lessons.CONDITIONS if k != "info"]                # what a rule may ask of a stock; the facts about companies come only once a week
BUY, KEEP, LOSS = (2, 4), (1, 3), (15, 35)
STAGES = {"scan": "סריקה רחבה: מה מאיץ, ומי המועמדים", "chain": "שרשרת הערך: מי מוכר מה למי, ואיפה צוואר הבקבוק", "numbers": "מספרים: כמה מההכנסות של כל חברה באמת תלויות בזה",
          "against": "הטענה נגד: מה כבר במחיר, ומי ניסה ונכשל", "league": "לקחי הליגה: מה עבד ומה לא אצל הבוטים עד השבוע", "chart": "הגרף והכלל: מי כבר זזה, ואיזה כלל קנייה מתאים"}
NIGHTS, SOURCES, SITES, WEEK_DAYS, CHANGES = 4, 10, 5, 10, 2       # what a bot stands on; how many changes a running bot may get in a week


def site(s: str) -> str:
    return urlparse(s).netloc.removeprefix("www.")


def proper(s) -> bool:
    return urlparse(str(s)).scheme in ("http", "https") and bool(site(str(s)))


# ---------------------------------------------------------------------- the research of the week
def studied(folder: Path) -> list[dict]:
    f = folder / "research.json"
    return json.loads(f.read_text()) if f.exists() else []


def lacking(subject: str, notes: list[dict], today: date, since: str = "") -> list[str]:
    """What the research of `subject` still needs before a bot may be built on it. The broad scan belongs to every subject."""
    mine = [n for n in notes if (n["subject"] == subject or n["stage"] == "scan") and n["at"] > since and (today - date.fromisoformat(n["at"][:10])).days <= WEEK_DAYS]
    out = [f"stage {k} ({v})" for k, v in STAGES.items() if k not in {n["stage"] for n in mine}]
    nights, sources = {n["at"][:10] for n in mine}, {s for n in mine for s in n["sources"]}
    if len(nights) < NIGHTS:
        out.append(f"{len(nights)} nights of research, {NIGHTS} are needed")
    if len(sources) < SOURCES or len({site(s) for s in sources}) < SITES:
        out.append(f"{len(sources)} sources from {len({site(s) for s in sources})} sites, {SOURCES} from {SITES} are needed")
    return out


def research(d: dict, now: datetime, folder: Path = STATE) -> dict:
    bad = [f"missing: {k}" for k in ("subject", "found", "next") if not str(d.get(k, "")).strip()]
    if d.get("stage") not in STAGES:
        bad.append(f"stage must be one of {', '.join(STAGES)}")
    if d.get("stage") != "league" and not d.get("sources") or not all(proper(s) for s in d.get("sources", [])):
        bad.append("sources: the addresses that were really read")
    if bad:
        raise ValueError("; ".join(bad))
    n = {"at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")} | {k: d.get(k, []) for k in ("stage", "subject", "found", "next", "sources")}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "research.json").write_text(json.dumps([*studied(folder), n], ensure_ascii=False, indent=1))
    return n


# ---------------------------------------------------------------------- the rule
def broken(rule) -> list[str]:
    """A rule is put together from the conditions that the league has measured."""
    if not isinstance(rule, dict):
        return ["rule: {buy, keep, every, stop}"]
    out, buy, keep = [], rule.get("buy") or [], rule.get("keep") or []
    if not BUY[0] <= len(set(buy)) <= BUY[1] or set(buy) - set(MENU):
        out.append(f"rule.buy: {BUY[0]} to {BUY[1]} of {', '.join(MENU)}")
    if not KEEP[0] <= len(set(keep)) <= KEEP[1] or set(keep) - set(MENU):
        out.append(f"rule.keep: {KEEP[0]} to {KEEP[1]} of {', '.join(MENU)}")
    if rule.get("every") not in ("day", "week"):
        out.append("rule.every: day or week")
    if not isinstance(rule.get("stop"), (int, float)) or not LOSS[0] <= rule["stop"] <= LOSS[1]:
        out.append(f"rule.stop: a fall of {LOSS[0]} to {LOSS[1]} percent")
    return out


def holds(names, r: pd.Series) -> bool:
    """The tests of lessons.py, on a row of trader.measure."""
    f = pd.DataFrame([{"over200": r["over200"] - 1, "peak": r["peak"] - 1, "vol": -r["calm"] * 252 ** 0.5, **{k: r[k] for k in ("quarter", "year", "week", "volume10")}}]).astype(float)
    return all(bool(lessons.CONDITIONS[k][1](f).iloc[0]) for k in names)


def said(rule: dict) -> tuple[str, str]:
    say = lambda names: ", וגם ".join(lessons.CONDITIONS[k][0] for k in names)
    return (f"{'כל יום' if rule['every'] == 'day' else 'פעם בשבוע'}: מהרשימה, רק מניה שמתקיים בה: {say(rule['buy'])}.",
            f"פעם בשבוע, כשכבר לא מתקיים: {say(rule['keep'])}. או כשהמחקר מוציא אותה, ירידה של {rule['stop']:g}% מהקנייה, או סוף התקופה.")


# ---------------------------------------------------------------------- the definition
def problems(d: dict, known: list[dict], x: pd.DataFrame, today: date, notes: list[dict] = ()) -> list[str]:
    """Why a definition cannot be locked. `x`: trader.measure of its stocks."""
    out = [f"missing: {k}" for k in TEXT if not str(d.get(k, "")).strip()]
    stocks, sources = d.get("stocks") or {}, d.get("sources") or []
    if not STOCKS[0] <= len(stocks) <= STOCKS[1]:
        out.append(f"{len(stocks)} stocks, {STOCKS[0]} to {STOCKS[1]} are needed")
    out += [f"{k}: no reason" for k, v in stocks.items() if not str(v).strip()]
    out += broken(d.get("rule"))
    learned = d.get("lessons") or []
    if len(learned) < 2 or not all(isinstance(z, dict) and str(z.get("lesson", "")).strip() and str(z.get("used", "")).strip() for z in learned):
        out.append("lessons: at least two of {lesson, used}, what the bots taught until this week and what it changed here")
    if not isinstance(d.get("months"), int) or not MONTHS[0] <= d["months"] <= MONTHS[1]:
        out.append(f"months must be {MONTHS[0]} to {MONTHS[1]}")
    if not d.get("built_on"):
        out.append("built_on: which recorded findings it stands on")
    out += lacking(str(d.get("subject", "")), list(notes), today, known[-1]["added"] if known else "")
    if len(sources) < 3 or not all(proper(s) for s in sources) or len({site(s) for s in sources}) < 2:
        out.append("at least three sources from two sites are needed")
    if known and (today - date.fromisoformat(known[-1]["added"][:10])).days < GAP_DAYS:
        out.append(f"this week already has a bot: {known[-1]['name']}")
    for k in known:
        same = set(stocks) & set(k["stocks"])
        if stocks and len(same) > OVERLAP * len(stocks):
            out.append(f"too much like {k['name']}: {', '.join(sorted(same))}")
    return out + unfit(stocks, x)


def unfit(stocks, x: pd.DataFrame) -> list[str]:
    out = []
    for q in stocks:
        if q not in x.index or not x["atr"].get(q, np.nan) > 0 or not x["traded"][q]:
            out.append(f"{q}: no prices")
        elif x["price"][q] < LEAST_PRICE or x["money"][q] < LEAST_MONEY:
            out.append(f"{q}: too small, price {x['price'][q]:.2f}, {x['money'][q] / 1e6:.1f}M$ a day")
    return out


def definitions(folder: Path) -> list[dict]:
    f = folder / "bots.json"
    return json.loads(f.read_text()) if f.exists() else []


def pictures(symbols, last, market: dict | None = None):
    """The picture of `symbols`, and the prices of those that the trader has not downloaded."""
    have = market["picture"] if market else pd.DataFrame()
    other = sorted(set(symbols) - (set(market["panel"].symbols) if market else set()))
    if not other:
        return have, None
    panel, _, failed = load_panel(other, str((pd.Timestamp(last) - timedelta(days=T.HISTORY_DAYS)).date()), str(last), 6)
    if failed:
        raise ConnectionError(f"no prices for {failed}")
    return pd.concat([have, T.picture(panel)]) if len(panel.symbols) else have, panel


def add(d: dict, now: datetime, folder: Path = STATE) -> dict:
    known, last = definitions(folder), last_complete_session(now)
    d = d | {"stocks": {k.strip().upper(): v for k, v in (d.get("stocks") or {}).items()}}
    bad = problems(d, known, pictures(d["stocks"], last)[0], now.date(), studied(folder)) if d["stocks"] else ["no stocks"]
    if bad:
        raise ValueError("; ".join(bad))
    d = {"id": f"week-{len(known) + 1:03d}", "added": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "session": str(next_open(now))} | {k: d[k] for k in ("subject", *TEXT, "rule", "months", "stocks", "built_on", "sources", "lessons")} | {"changes": [], "league": lessons.summary(weekly=folder)}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "bots.json").write_text(json.dumps([*known, d], ensure_ascii=False, indent=1))
    return d


def change(c: dict, now: datetime, folder: Path = STATE) -> dict:
    """The research goes on after a bot was built: a stock joins, a stock leaves, or the whole idea is closed."""
    known, last = definitions(folder), last_complete_session(now)
    d = next((d for d in known if d["id"] == c.get("bot")), None)
    if d is None:
        raise ValueError(f"no such bot: {c.get('bot')}")
    action, q, current, bad = c.get("action"), str(c.get("symbol", "")).strip().upper(), listed(d), []
    if action not in ("add", "drop", "close"):
        bad.append("action must be add, drop or close")
    if not str(c.get("why", "")).strip() or not proper(c.get("source", "")):
        bad.append("a reason and the address of its source are needed")
    if action == "drop" and q not in current or action == "add" and q in {*d["stocks"], *(z["symbol"] for z in d["changes"])}:
        bad.append(f"{q}: {'not in the bot' if action == 'drop' else 'is or was in the bot'}")
    if action == "add":
        if len(current) >= STOCKS[1]:
            bad.append(f"already {STOCKS[1]} stocks")
        if sum(z["action"] == "add" and (now.date() - date.fromisoformat(z["at"][:10])).days < GAP_DAYS for z in d["changes"]) >= CHANGES:
            bad.append(f"{CHANGES} stocks joined this week already")
        bad += unfit([q], pictures([q], last)[0])
    if bad:
        raise ValueError("; ".join(bad))
    z = {"at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "session": str(next_open(now)), "action": action, "symbol": "" if action == "close" else q, "why": c["why"], "source": c["source"]}
    d["changes"].append(z)
    (folder / "bots.json").write_text(json.dumps(known, ensure_ascii=False, indent=1))
    return z


def listed(d: dict, entry: str = "9999") -> dict[str, str]:
    """The stocks of a bot with their reasons, after the changes that count for the open of `entry`."""
    out = dict(d["stocks"])
    for z in d["changes"]:
        if z["session"] <= entry and z["action"] == "add":
            out[z["symbol"]] = z["why"]
        elif z["session"] <= entry and z["action"] == "drop":
            out.pop(z["symbol"], None)
    return out


# ---------------------------------------------------------------------- the trades
def alike(stocks, x: pd.DataFrame, taken: set) -> dict[str, str]:
    """For every stock the one that looks most like it and belongs to no weekly bot."""
    f = pd.DataFrame({"money": x["money"], "swing": x["atr"] / x["price"], "quarter": x["quarter"], "year": x["year"]}).rank(pct=True).fillna(0.5)
    able = x.index[(x["price"] >= LEAST_PRICE) & (x["money"] >= LEAST_MONEY) & x["traded"].astype(bool) & (x["atr"] > 0) & ~x.index.isin(T.FUNDS)]
    out, free = {}, [q for q in able if q not in taken and q not in set(stocks)]
    for q in stocks:
        best = ((f.loc[free] - f.loc[q]) ** 2).sum(axis=1).idxmin()
        out[q] = best
        free.remove(best)
    return out


def measured(r: pd.Series) -> str:
    return f"{'מעל' if r['above200'] else 'מתחת ל'}{' ' if r['above200'] else '-'}ממוצע 200 יום, תנועת 3 חודשים {r['quarter']:+.1f} ביחס לרגיל, מחזור פי {r['volume10']:.1f} מהרגיל"


def decide(b: T.Sleeve, d: dict, stocks, x: pd.DataFrame, entry: str, end: str, weekly: bool, spent: list, stamp: str, joined: set = frozenset()) -> list[str]:
    """Marks the sales and adds the orders for the open of `entry`. Returns what is bought."""
    over = entry >= end
    for p in b.positions:
        if p.missing or p.exit_reason:
            continue
        if p.symbol not in stocks:
            p.exit_reason = "idea"
        elif over:
            p.exit_reason = "time"
        elif p.last_close <= (1 - d["rule"]["stop"] / 100) * p.entry_price:
            p.exit_reason = "stop"
            spent.append(p.symbol)
        elif weekly and p.symbol in x.index and not holds(d["rule"]["keep"], x.loc[p.symbol]):
            p.exit_reason = "rank"
    if over:
        return []
    held, out = b.held(), []
    for q in stocks if weekly or d["rule"]["every"] == "day" else [q for q in stocks if q in joined]:
        if q in held or q in spent or q not in x.index or not x["atr"][q] > 0 or not x["traded"][q] or not holds({*d["rule"]["buy"], *d["rule"]["keep"]}, x.loc[q]):
            continue
        b.orders.append(Order(q, entry, float(x["atr"][q]), float(cost_per_side(x["money"][[q]], T.TIERS).iloc[0]), float(x["price"][q]), stamp))
        out.append(q)
    return out


def load(folder: Path) -> dict:
    f = folder / "state.json"
    s = json.loads(f.read_text()) if f.exists() else {}
    for v in s.values():
        v["bot"], v["twin"] = T.Sleeve.from_dict(v["bot"]), T.Sleeve.from_dict(v["twin"])
    return s


def run(market: dict, folder: Path = STATE, write: bool = True) -> dict:
    """`market`: what trader.run has downloaded. Plays the new sessions of every weekly bot and decides for the next open."""
    known, s, last, entry = definitions(folder), load(folder), market["last"], market["entry"]
    if not known:
        return s
    live = {k: v for k, v in s.items() if not v.get("done")}
    fresh = [d for d in known if d["id"] not in s and d["session"] <= entry]
    need = {q for v in live.values() for side in ("bot", "twin") for q in {*v["pairs"], *v["pairs"].values(), *v[side].held()}} | {q for d in known if d in fresh or d["id"] in live for q in listed(d, entry)}
    x, more = pictures(need, last, market)
    have, moves = set(market["panel"].symbols), T.moves(market["spy"])
    rows, closed, bought = [], [], []
    for k, v in live.items():
        for t in market["panel"].sessions[market["panel"].sessions > v["last"]]:
            m = dict(moves.loc[t]) | ({"overnight": 1.0} if str(t.date()) == v["start"] else {})
            bar = lambda q: market["panel"].bar(q, t) if q in have else more.bar(q, t) if more is not None else None
            for side in ("bot", "twin"):
                closed += [c | {"side": side} for c in v[side].session(str(t.date()), bar, m)]
            v["spy"], v["last"] = v["spy"] * m["overnight"] * m["intraday"], str(t.date())
            rows.append({"date": v["last"], "bot": k, "value": round(v["bot"].equity, 1), "twin": round(v["twin"].equity, 1), "spy": round(v["spy"], 1)})
        if entry > v["end"] and not any(v[z].positions or v[z].orders for z in ("bot", "twin")):
            v["done"] = True
    if market["on_time"]:
        taken = {q for d in known for q in {*d["stocks"], *(z["symbol"] for z in d["changes"])}}
        for d in fresh:
            lost = [q for q in d["stocks"] if q not in x.index]
            if lost:
                raise ConnectionError(f"{d['id']}: no prices for {lost}")
            rules = Rules(len(d["stocks"]), 0, 0, 0, 0, T.COMMISSION)
            s[d["id"]] = live[d["id"]] = {"start": entry, "last": str(last), "end": str((pd.Timestamp(entry) + pd.DateOffset(months=d["months"])).date()), "spy": CAPITAL, "decided": None, "week": None,
                                          "pairs": alike(d["stocks"], x, taken), "spent": {"bot": [], "twin": []}, "bot": T.Sleeve(d["id"], CAPITAL, rules), "twin": T.Sleeve(d["id"], CAPITAL, rules)}
        for d in known:
            v = live.get(d["id"])
            if v is None or v.get("done") or v["decided"] == str(last):
                continue
            now_in, before = listed(d, entry), {*v["pairs"], *v["pairs"].values()}
            for q in [q for q in v["pairs"] if q not in now_in]:
                del v["pairs"][q]                                                # the twin leaves with its stock
            for q in [q for q in now_in if q not in v["pairs"] and q in x.index]:
                v["pairs"] |= alike([q], x, taken | set(v["pairs"].values()) | v["twin"].held())
            if any(z["action"] == "close" and z["session"] <= entry for z in d["changes"]):
                v["pairs"], v["end"] = {}, min(v["end"], entry)
            for side in ("bot", "twin"):
                v[side].rules.slots = max(len(v["pairs"]), len(v[side].positions), 1)
            weekly = v["week"] is None or v["week"] != week_of(last) and last >= T.decision_session(last)
            for side, stocks in (("bot", list(v["pairs"])), ("twin", list(v["pairs"].values()))):
                for q in decide(v[side], d, stocks, x, entry, v["end"], weekly, v["spent"][side], market["stamp"], set(stocks) - before):
                    bought.append({"bot": d["id"], "side": side, "symbol": q, "decided": str(last), "entry": entry, "why": (now_in[q] if side == "bot" else f"התאום של {next(a for a, b in v['pairs'].items() if b == q)}") + " | " + measured(x.loc[q])})
            v["decided"], v["week"] = str(last), week_of(last) if weekly else v["week"]
    if write:
        append_csv(folder / "equity.csv", rows)
        append_csv(folder / "trades.csv", closed)
        append_csv(folder / "buys.csv", bought)
        (folder / "state.json").write_text(json.dumps({k: v | {"bot": v["bot"].to_dict(), "twin": v["twin"].to_dict()} for k, v in s.items()}, ensure_ascii=False))
        (folder / "REPORT.md").write_text(render(folder, s))
    return s


# ---------------------------------------------------------------------- the reports
def csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame()


def score(s: dict) -> dict | None:
    """All weekly bots together, in percent since each one started: against the index and against the twins."""
    v = [v for v in s.values() if v["last"] >= v["start"]]
    if not v:
        return None
    a = np.array([[z["bot"].equity, z["twin"].equity, z["spy"]] for z in v]) / CAPITAL * 100 - 100
    return {"count": len(v), "bot": round(a[:, 0].mean(), 2), "twin": round(a[:, 1].mean(), 2), "spy": round(a[:, 2].mean(), 2), "ahead": int((a[:, 0] > a[:, 2]).sum()), "ahead_twin": int((a[:, 0] > a[:, 1]).sum())}


def progress(folder: Path = STATE, now: date | None = None) -> str:
    """One line: how far the research of this week has come."""
    known, now = definitions(folder), now or datetime.now(timezone.utc).date()
    notes = [n for n in studied(folder) if n["at"] > (known[-1]["added"] if known else "") and (now - date.fromisoformat(n["at"][:10])).days <= WEEK_DAYS]
    if not notes:
        return "המחקר לבוט הבא עוד לא התחיל."
    return f"המחקר לבוט הבא: {len({n['stage'] for n in notes})} מתוך {len(STAGES)} שלבים, {len({s for n in notes for s in n['sources']})} מקורות. הנושא המוביל: {notes[-1]['subject']}."


def today(folder: Path = STATE) -> str:
    known, s = definitions(folder), load(folder)
    if not known:
        return f"**הבוט השבועי:** {progress(folder)}"
    c, new = score(s), known[-1]
    text = f"**הבוטים השבועיים:** {len(known)}. האחרון: {new['name']}"
    return text + (f". בממוצע {T.pct(c['bot'])}, המדד {T.pct(c['spy'])}, התאומים {T.pct(c['twin'])}." if c else ", מתחיל בפתיחה הבאה.") + " " + progress(folder)


def render(folder: Path, s: dict) -> str:
    out = ["# הבוטים השבועיים, על הנייר", "", "בוט חדש כל שבוע ממה שנלמד בסריקות הלילה. הכללים ואיך נשפוט: פרוטוקול 33 ב-[PROTOCOL.md](../../PROTOCOL.md).", "",
           "| בוט | התחיל | הבוט | התאום | S&P 500 | מניות |", "|---|---|---|---|---|---|"]
    for d in definitions(folder):
        v = s.get(d["id"])
        if v:
            out.append(f"| {d['name']} | {v['start']} | " + " | ".join(T.pct(100 * (z / CAPITAL - 1)) for z in (v["bot"].equity, v["twin"].equity, v["spy"])) + f" | {' '.join(d['stocks'])} |")
    return "\n".join(out) + "\n"


def page(folder: Path = STATE) -> dict:
    s, e, tr, buys = load(folder), csv(folder / "equity.csv"), csv(folder / "trades.csv"), csv(folder / "buys.csv")
    grow, bots = lambda v: [round(100 * (z / CAPITAL - 1), 2) for z in v], []
    for d in reversed(definitions(folder)):
        v, mine = s.get(d["id"]), e[e["bot"] == d["id"]] if len(e) else e
        why = {(r.symbol, r.entry): r.why for r in buys[(buys["bot"] == d["id"]) & (buys["side"] == "bot")].itertuples()} if len(buys) else {}
        gone = tr[(tr["book"] == d["id"]) & (tr["side"] == "bot")].iloc[::-1] if len(tr) else tr
        bots.append({k: d[k] for k in ("id", *TEXT, "changes", "built_on", "sources", "months")} | {"buys": said(d["rule"])[0], "sells": said(d["rule"])[1], "lessons": d["lessons"], "start": v["start"] if v else d["session"], "end": v["end"] if v else "", "done": bool(v and v.get("done")),
                     "stocks": listed(d), "twins": list(v["pairs"].values()) if v else [], "dates": list(mine["date"]) if len(mine) else [], **{k: grow(mine[c]) if len(mine) else [] for k, c in (("live", "value"), ("twin", "twin"), ("spy", "spy"))},
                     "held": [[p.symbol, p.entry_session, round(p.entry_price, 2), round(100 * (p.last_close / p.entry_price - 1), 1), T.WHY.get(p.exit_reason, ""), why.get((p.symbol, p.entry_session), "")] for p in v["bot"].positions] if v else [],
                     "wait": [[o.symbol, why.get((o.symbol, o.session), "")] for o in v["bot"].orders] if v else [],
                     "closed": [[t.symbol, t.entry, t.exit, round(float(t.return_pct), 1), T.WHY[t.reason], why.get((t.symbol, t.entry), ""), ""] for t in gone.head(15).itertuples()], "count": len(gone), "won": int((gone["return_pct"].astype(float) > 0).sum()) if len(gone) else 0,
                     "risk": [metrics.measures(mine["value"], mine["spy"], CAPITAL), metrics.measures(mine["spy"], mine["spy"], CAPITAL)] if len(mine) else None})
    since = definitions(folder)[-1]["added"] if bots else ""
    return {"bots": bots, "score": score(s), "progress": progress(folder), "learned": [{k: z[k] for k in ("name", "past", "live", "trust")} for z in lessons.summary(weekly=folder)["rows"]], "ripe": lessons.summary(weekly=folder)["ripe"], "research": [n | {"stage": STAGES[n["stage"]].split(":")[0]} for n in studied(folder) if n["at"] > since][::-1]}


def knowledge(folder: Path = STATE) -> str:
    themes = T.ROOT / "state" / "themes"
    out = ["# scans"] + [f"{r['at'][:10]} {r['note']}" for r in csv(themes / "scans.csv").to_dict("records")]
    out += ["", "# ideas: bought, watched and rejected"] + [f"{r['session']} {r['action']} {r['symbol']} | {r['theme']} | {r['why']}" for r in csv(themes / "ideas.csv").to_dict("records")]
    out += ["", "# weekly bots so far"] + [f"{d['session']} {d['name']} | {said(d['rule'])[0]} | {' '.join(d['stocks'])}" for d in definitions(folder)]
    notes = studied(folder)
    last = definitions(folder)[-1]["added"] if definitions(folder) else ""
    out += ["", "# research since the last bot"] + [f"{n['at'][:10]} {n['stage']} | {n['subject']} | {n['found']} | next: {n['next']} | {' '.join(n['sources'])}" for n in notes if n["at"] > last]
    for q in dict.fromkeys(n["subject"] for n in notes if n["at"] > last):
        out.append(f"still needed for {q}: " + ("; ".join(lacking(q, notes, datetime.now(timezone.utc).date(), last)) or "nothing, a bot may be built"))
    return "\n".join(out) + "\n\n" + lessons.text(lessons.summary(weekly=folder))


def main(argv: list[str], now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    if argv[:1] == ["knowledge"]:
        print(knowledge())
    elif argv[:1] == ["report"]:
        STATE.mkdir(parents=True, exist_ok=True)
        (STATE / "REPORT.md").write_text(render(STATE, load(STATE)))
    elif argv[:1] and argv[0] in ("add", "change", "research") and len(argv) == 2:
        try:
            d = {"add": add, "change": change, "research": research}[argv[0]](json.loads(Path(argv[1]).read_text()), now)
        except ValueError as e:
            print("NOT KEPT:", e)
            return 1
        print("kept:", {k: v for k, v in d.items() if k in ("id", "name", "stage", "action", "symbol", "session")}, "" if argv[0] == "research" else "Now run: python -m bot.trader run")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
