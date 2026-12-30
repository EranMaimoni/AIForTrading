"""Third paper book, "trends": ideas about material changes in the world, written down before their price is known.

    python -m bot.themes report                          value the book and rewrite the report
    python -m bot.themes look SYMBOL [SYMBOL...]         price and volume picture
    python -m bot.themes buy|watch|reject SYMBOL --theme ... --event YYYY-MM-DD --change ... --why ... --breaks ... --months N --source URL --source URL
    python -m bot.themes sell SYMBOL --why ... --source URL
    python -m bot.themes note "what was scanned, what was found"

The ideas come from a daily reading of the news; this file only enforces the rules and keeps the score.
The ledger is append-only and the whole book is recomputed from it every time. Money without an idea sits in SPY,
so the difference from SPY comes only from the ideas. An idea without unusual volume is watched, and bought only when the
volume comes. Watched and rejected ideas are followed too, to see whether the waiting and the filter help.
Nothing is ever sent to a broker.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from .prices import fetch
from .run import NEW_YORK, append_csv, last_complete_session, next_open

STATE = Path(__file__).resolve().parents[1] / "state" / "themes"
CAPITAL, SLOTS, PER_THEME, STOP = 10_000.0, 10, 3, 0.70
STOCK_COST, SPY_COST = 0.001, 0.0002             # per side
MIN_PRICE, MIN_VOLUME, MIN_DAYS = 5.0, 20e6, 20
EVENT_DAYS, MAX_RUN, MAX_MONTHS = 30, 0.25, 12   # the change is recent, and the stock has not already jumped
HOT, WATCH_DAYS = 1.5, 180                       # volume of 10 days against the 120 before them; how long an idea may wait for it
FIELDS = ("decided_at", "session", "action", "symbol", "theme", "event", "change", "why", "breaks", "months", "sources")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def key(r: dict) -> str:
    return f"{r['symbol']}@{r['session']}"


def ratios(bars: pd.DataFrame, start: str) -> dict[str, list[float]]:
    """{day: [open, close]} relative to the first open on or after `start`, dividends and splits included."""
    b = bars[bars.index >= start]
    if b.empty:
        return {}
    first = b["open"].iloc[0] * b["factor"].iloc[0]
    return {str(d.date()): [round(o * f / first, 6), round(c * f / first, 6)] for d, o, c, f in zip(b.index, b["open"], b["close"], b["factor"])}


def picture(bars: pd.DataFrame, spy: pd.DataFrame) -> dict:
    """Is something developing? Unusual volume, above the 50-day average, and ahead of SPY over the last 10 days."""
    c, m, v = bars["close"] * bars["factor"], spy["close"] * spy["factor"], bars["dollar_volume"]
    back = lambda n: float(c.iloc[-1] / c.iloc[-1 - n] - m.iloc[-1] / m.asof(c.index[-1 - n])) if len(c) > n else float("nan")
    old = v.iloc[-130:-10]
    out = {"volume": float(v.tail(10).mean() / old.median()) if len(old) >= 20 else float("nan"), "average50": float(c.iloc[-1] / c.tail(50).mean() - 1), "high": float(c.iloc[-1] / c.tail(252).max() - 1), "d10": back(10), "d63": back(63)}
    return out | {"signal": out["volume"] >= HOT and out["average50"] > 0 and out["d10"] > 0}


def long_view(bars: pd.DataFrame) -> str:
    """For information, not a rule (protocol 11): distance from the 200-week average, and the weekly RSI of the last 4 weeks."""
    c = bars["close"] * bars["factor"]
    week = c.groupby(c.index.to_period("W-FRI")).last()
    move = week.diff()
    up, down = (x.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() for x in (move.clip(lower=0), -move.clip(upper=0)))
    rsi = (100 * up / (up + down)).tail(4)
    far = f"{c.iloc[-1] / c.tail(1000).mean() - 1:+.0%}" if len(c) >= 740 else "short history"
    return f"200-week average {far} | weekly RSI {' '.join(f'{x:.0f}' for x in rsi)}"


def simulate(ideas: list[dict], marks: dict, spy: pd.DataFrame, start: str, slots: int = SLOTS, stop: float = STOP) -> dict:
    """Replay the ledger. `marks` holds the ratios of every idea; a stock without a new price keeps its last one."""
    days = [str(d.date()) for d in spy.index if str(d.date()) >= start]
    so, sc = (dict(zip(days, (spy[k] * spy["factor"])[spy.index >= start])) for k in ("open", "close"))
    out = {"days": [], "open": {}, "closed": [], "failed": []}
    if not days:
        return out
    units, held, leave = CAPITAL * (1 - SPY_COST) / so[days[0]], {}, {}
    rival = units
    for day in days:
        for r in ideas:                                                   # exits first: they free a place
            if r["session"] == day and r["action"] == "sell":
                leave.update({k: "sold" for k, p in held.items() if p["symbol"] == r["symbol"]})
        for k, p in list(held.items()):
            if day >= p["until"]:
                leave.setdefault(k, "time")
            if k in leave:
                p["ratio"] = marks.get(k, {}).get(day, [p["ratio"]])[0]
                units += p["paid"] * p["ratio"] * (1 - STOCK_COST) * (1 - SPY_COST) / so[day]
                out["closed"].append(p | {"left": day, "reason": leave.pop(k), "spy": so[day] / p["spy_in"]})
                del held[k]
        for r in ideas:
            if r["session"] != day or r["action"] != "buy":
                continue
            k = key(r)
            if day not in marks.get(k, {}):
                out["failed"].append(k)
                continue
            total = units * so[day] + sum(p["paid"] * marks[q].get(day, [p["ratio"]])[0] for q, p in held.items())
            amount = min(total / slots, units * so[day])
            units -= amount / so[day]
            until = str((pd.Timestamp(day) + pd.DateOffset(months=int(r["months"]))).date())
            held[k] = r | {"paid": amount * (1 - STOCK_COST) * (1 - SPY_COST), "ratio": 1.0, "until": until, "spy_in": so[day]}
        for k, p in held.items():
            p["ratio"] = marks.get(k, {}).get(day, [0, p["ratio"]])[1]
            if p["ratio"] <= stop:
                leave.setdefault(k, "stop")
        value = units * sc[day] + sum(p["paid"] * p["ratio"] for p in held.values())
        out["days"].append({"session": day, "value": round(value, 2), "SPY": round(rival * sc[day], 2)})
    out["open"] = {k: p | {"spy": sc[days[-1]] / p["spy_in"], "leaving": leave.get(k, "")} for k, p in held.items()}
    return out


def followed(ideas: list[dict], marks: dict, spy: pd.DataFrame, action: str) -> list[float]:
    """Result minus SPY of every idea with this action, held to its horizon and without stop or early sale: the pure quality of the choice."""
    out, close, opened = [], spy["close"] * spy["factor"], spy["open"] * spy["factor"]
    for r in ideas:
        m = marks.get(key(r), {})
        until = str((pd.Timestamp(r["session"]) + pd.DateOffset(months=int(r["months"] or 0))).date())
        days = [d for d in m if d <= until]
        if r["action"] == action and days:
            out.append(m[max(days)][1] - close[max(days)] / opened[min(m)])
    return out


def check(r: dict, ideas: list[dict], book: dict, bars: pd.DataFrame | None, spy: pd.DataFrame, today: date) -> list[str]:
    """Reasons to refuse an idea. An empty list means it may be written down."""
    bad = [f"missing: {k}" for k in ("theme", "change", "why", "breaks") if not r[k].strip()]
    if len({urlparse(u).netloc.removeprefix("www.") for u in r["sources"].split() if u.startswith("http")}) < 2:
        bad.append("two sources from different sites are needed")
    if not 1 <= int(r["months"]) <= MAX_MONTHS:
        bad.append(f"the horizon must be 1 to {MAX_MONTHS} months")
    age = (today - date.fromisoformat(r["event"])).days
    waited = [x for x in ideas if x["action"] == "watch" and x["symbol"] == r["symbol"] and x["event"] == r["event"] and (today - date.fromisoformat(x["decided_at"][:10])).days <= WATCH_DAYS]
    if age < 0 or (age > EVENT_DAYS and not (r["action"] == "buy" and waited)):
        bad.append(f"the change happened {age} days ago; allowed 0 to {EVENT_DAYS}")
    if bars is None or len(bars) < MIN_DAYS:
        return bad + ["no price history"]
    if (spy.index[-1] - bars.index[-1]).days > 4:
        bad.append("the stock has no recent price")
    if bars["close"].iloc[-1] < MIN_PRICE or bars["dollar_volume"].tail(60).median() < MIN_VOLUME:
        bad.append("price or trading volume too low")
    if r["action"] != "buy":
        return bad
    if not picture(bars, spy)["signal"]:
        bad.append("no unusual volume with a rising price yet: write it as watch")
    before = lambda b: (b["close"] * b["factor"])[b.index < r["event"]]
    if len(before(bars)) and len(before(spy)):
        run = (bars["close"] * bars["factor"]).iloc[-1] / before(bars).iloc[-1] - (spy["close"] * spy["factor"]).iloc[-1] / before(spy).iloc[-1]
        if run > MAX_RUN:
            bad.append(f"already {run:+.0%} against SPY since the change: probably priced in")
    sold = {x["symbol"] for x in ideas if x["action"] == "sell" and x["session"] >= r["session"]}
    active = [p for p in book["open"].values() if p["symbol"] not in sold and not p["leaving"]]
    active += [x for x in ideas if x["action"] == "buy" and x["session"] > (book["days"][-1]["session"] if book["days"] else "")]
    if any(p["symbol"] == r["symbol"] for p in active):
        bad.append("already in the book")
    if len(active) >= SLOTS:
        bad.append(f"the book is full ({SLOTS})")
    if sum(p["theme"] == r["theme"] for p in active) >= PER_THEME:
        bad.append(f"already {PER_THEME} stocks in this theme")
    if any(x["action"] == "buy" and x["session"] == r["session"] for x in ideas):
        bad.append("one new idea per session")
    return bad


def value(state: Path, now: datetime, slots: int = SLOTS, stop: float = STOP):
    """Refresh prices and replay: (ideas, marks, spy, book)."""
    ideas, path = read(state / "ideas.csv"), state / "marks.json"
    saved = json.loads(path.read_text()) if path.exists() else {"start": str(next_open(now)), "marks": {}}
    marks, last = saved["marks"], str(last_complete_session(now))
    spy = fetch("SPY", "2025-10-01", last)
    if spy is None or str(spy.index[-1].date()) < last:
        raise RuntimeError(f"no SPY price for {last}; nothing was written")
    spy = spy[spy.index <= last]
    stale = []
    for r in ideas:
        if r["action"] == "sell" or r["session"] > last:
            continue
        bars = fetch(r["symbol"], r["session"], last)
        new = ratios(bars[bars.index <= last], r["session"]) if bars is not None else {}
        if key(r) not in marks or (new and min(new) == min(marks[key(r)], default="")):
            marks[key(r)] = marks.get(key(r), {}) | new
        if last not in marks[key(r)]:
            stale.append(r["symbol"])
    book = simulate(ideas, marks, spy, saved["start"], slots, stop)
    book["stale"] = sorted(set(stale))
    state.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, separators=(",", ":")))
    return ideas, marks, spy, book


WHY_OUT = {"sold": "הסיבה לקנייה נשברה", "time": "נגמר הזמן שנקבע", "stop": "ירדה 30%"}


def render(ideas, marks, spy, book, notes) -> str:
    pct = lambda x: f"\u200e{100 * x:+.1f}%"
    clean = lambda s: str(s).replace("|", "/").replace("\n", " ")
    L = ["# תיק המגמות - נייר בלבד", ""]
    if book["days"]:
        d = book["days"][-1]
        L += [f"נכון לסגירה של {d['session']}", "", "| | שווי | תשואה |", "|---|---|---|", f"| **תיק המגמות** | {d['value']:,.0f}$ | {pct(d['value'] / CAPITAL - 1)} |", f"| SPY | {d['SPY']:,.0f}$ | {pct(d['SPY'] / CAPITAL - 1)} |", ""]
    else:
        L += ["התיק מתחיל בפתיחה הבאה. כל 10,000 הדולר ב-SPY עד שיש רעיון.", ""]
    if book.get("stale"):
        L += [f"**אין מחיר חדש:** {', '.join(book['stale'])}. השווי נשאר לפי המחיר האחרון.", ""]
    if book["failed"]:
        L += [f"**לא נקנו, לא היה מחיר בפתיחה:** {', '.join(book['failed'])}", ""]
    last = book["days"][-1]["session"] if book["days"] else ""
    waiting = [r for r in ideas if r["session"] > last and r["action"] in ("buy", "sell")]
    if waiting:
        L += ["## פקודות לפתיחה הבאה", ""] + [f"- {'לקנות' if r['action'] == 'buy' else 'למכור'} **{r['symbol']}** ב-{r['session']}: {clean(r['why'])}" for r in waiting] + [""]
    L += ["## מוחזקות", ""]
    if book["open"]:
        L += ["| מניה | מגמה | תוצאה | SPY באותו זמן | עד | מה ישבור את הרעיון |", "|---|---|---|---|---|---|"]
        L += [f"| **{p['symbol']}** | {clean(p['theme'])} | {pct(p['ratio'] - 1)} | {pct(p['spy'] - 1)} | {p['until']} | {clean(p['breaks'])} |" for p in book["open"].values()]
    else:
        L.append("אין. הכסף ב-SPY.")
    if book["closed"]:
        L += ["", "## נמכרו", "", "| מניה | מגמה | תוצאה | SPY באותו זמן | יצאה | סיבה |", "|---|---|---|---|---|---|"]
        L += [f"| {p['symbol']} | {clean(p['theme'])} | {pct(p['ratio'] - 1)} | {pct(p['spy'] - 1)} | {p['left']} | {WHY_OUT[p['reason']]} |" for p in book["closed"]]
    bought = {(r["symbol"], r["event"]) for r in ideas if r["action"] == "buy"}
    wait = [r for r in ideas if r["action"] == "watch" and (r["symbol"], r["event"]) not in bought]
    if wait:
        L += ["", "## מחכות לווליום", ""] + [f"- **{r['symbol']}**, {clean(r['theme'])}, מ-{r['decided_at'][:10]}" for r in wait]
    L += ["", "## האם הסינון שווה משהו?", "", "| | כמות | ממוצע מול SPY | ניצחו את SPY |", "|---|---|---|---|"]
    for a, name in (("buy", "רעיונות שנקנו"), ("watch", "מהרגע שנכנסו למעקב"), ("reject", "רעיונות שנדחו")):
        x = followed(ideas, marks, spy, a)
        L.append(f"| {name} | {len(x)} | {pct(sum(x) / len(x)) if x else '-'} | {f'{sum(v > 0 for v in x)}' if x else '-'} |")
    L += ["", "עד 30 רעיונות סגורים ושנה של מעקב, אין כאן מסקנה.", ""]
    rows = [r for r in ideas][-15:][::-1]
    if rows:
        L += ["## רעיונות אחרונים", ""]
        for r in rows:
            L += [f"### {r['symbol']} - {({'buy': 'נקנה', 'watch': 'במעקב', 'reject': 'נדחה', 'sell': 'נמכר'})[r['action']]}, {r['decided_at'][:10]}", ""] + [f"- **{t}:** {r[k]}" for t, k in (("מגמה", "theme"), ("מה השתנה", "change"), ("למה", "why"), ("מה ישבור את זה", "breaks")) if r[k]] + ["- **מקורות:** " + ", ".join(f"[{urlparse(u).netloc.removeprefix('www.')}]({u})" for u in r["sources"].split()), ""]
    if notes:
        L += ["## יומן הסריקות", ""] + [f"- {n['at'][:10]}: {n['note']}" for n in notes[-14:][::-1]] + [""]
    return "\n".join(L)


def main(argv=None, state: Path = STATE, now: datetime | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("report", "look", "buy", "watch", "reject", "sell", "note"))
    p.add_argument("what", nargs="*", default=[])
    for name in ("theme", "event", "change", "why", "breaks"):
        p.add_argument(f"--{name}", default="")
    p.add_argument("--months", type=int, default=0)
    p.add_argument("--source", action="append", default=[])
    a, now = p.parse_args(argv), now or datetime.now(timezone.utc)
    names, a.what = a.what, " ".join(a.what)
    ideas, marks, spy, book = value(state, now)
    at = now.isoformat(timespec="seconds")
    if a.command == "note":
        append_csv(state / "scans.csv", [{"at": at, "note": a.what}])
    elif a.command == "look":
        for s in names or sorted({x["symbol"] for x in ideas if x["action"] == "watch"}):
            bars = fetch(s.upper(), str(now.date() - timedelta(days=1500)), str(last_complete_session(now)))
            v = picture(bars, spy) if bars is not None and len(bars) >= MIN_DAYS else None
            print(s.upper(), "no price" if v is None else f"{'SIGNAL' if v['signal'] else 'quiet '} volume x{v['volume']:.1f} | against the 50-day average {v['average50']:+.0%} | from the high {v['high']:+.0%} | against SPY: 10 days {v['d10']:+.0%}, 63 days {v['d63']:+.0%} | {long_view(bars)}")
        return 0
    elif a.command != "report":
        r = dict(zip(FIELDS, (at, str(next_open(now)), a.command, a.what.upper(), a.theme, a.event or str(now.astimezone(NEW_YORK).date()), a.change, a.why, a.breaks, a.months or "", " ".join(a.source))))
        if a.command == "sell":
            bad = [] if any(x["symbol"] == r["symbol"] for x in book["open"].values()) else ["not in the book"]
            bad += [] if a.why and a.source else ["a reason and a source are needed"]
        else:
            r["months"] = a.months
            bars = fetch(r["symbol"], "2026-01-01", str(last_complete_session(now)))
            bad = check(r, ideas, book, bars, spy, now.astimezone(NEW_YORK).date())
        if bad:
            print("REFUSED:", "; ".join(bad))
            return 1
        append_csv(state / "ideas.csv", [r])
        ideas.append({k: str(v) for k, v in r.items()})
        print("written:", a.command, r["symbol"], "for the open of", r["session"])
    (state / "REPORT.md").write_text(render(ideas, marks, spy, book, read(state / "scans.csv")))
    d = book["days"][-1] if book["days"] else None
    print("book", d or "starts at the next open", "| open:", ", ".join(f"{x['symbol']} {x['ratio'] - 1:+.1%}" for x in book["open"].values()) or "none", "| stale:", book["stale"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
