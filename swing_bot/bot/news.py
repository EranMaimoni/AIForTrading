"""One reader of the news for all the bots that get news (protocol 27).

    python -m bot.news look                      after the nightly run: the headlines of every stock that waits to be bought
    python -m bot.news look --new                before the open: only what was published since the night
    python -m bot.news verdict SYMBOL KIND --why "..." --source URL-or-headline-number [--date YYYY-MM-DD]     record a fact, and let every bot decide

Who gets news: the main bot, and `informed-NN`, the twins of the random bots `random-NN`. The code collects the headlines
and drops opinion; a language model reads what is left and records only facts with a source. Then every bot decides by its
own horizon. All before the open: nothing here can cancel a purchase that already happened.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import league as G
from . import trader as T
from .run import append_csv, next_open

STATE = T.ROOT / "state" / "news"
URL = "https://query1.finance.yahoo.com/v1/finance/search"
DAYS, SHOWN, HOLD = 30, 3, 60
KINDS = {"deal": ("נרכשת", 365), "doubt": ("חשד או ספק לגבי ההמשך", 90), "setback": ("הרעה אצל החברה", 30), "event": ("אירוע של הכול או כלום", 0)}
OPINION = {"Zacks", "Motley Fool", "Simply Wall St.", "Trefis", "Insider Monkey", "24/7 Wall St.", "TIKR", "Stocktwits", "MarketBeat", "Barchart", "Moby", "GuruFocus.com", "Benzinga", "StockStory"}
FACT = re.compile(r"(to be|being|be|been) (acquired|bought|taken)|acquired by|buyout|take.?private|tender offer|takeover|merg(er|e|ing)\b|acquisition by|(offer|bid|deal) (for|to buy)|"
                  r"\bprobes?\b|investigat|subpoena|\bDOJ\b|\bFTC\b|fraud|restat|auditor|going concern|short.?seller|short report|bankrupt|chapter 11|delist|\bdefault|"
                  r"\b(cuts?|lowers?|lowered|slash\w*|trims?|withdraws?|suspends?|reduces?)\b .{0,40}(guidance|outlook|forecast|dividend|view)|profit warning|\bwarns?\b|below (estimates|expectations|consensus)|"
                  r"\bpublic offering|stock offering|share offering|offering of|dilut|\blos(es|t)\b|terminat|\brecalls?\b|\bhalt|discontinu|scrap|fail(s|ed|ure)?\b|miss(es|ed)? |reject|complete response|PDUFA|clinical hold|"
                  r"verdict|\bruling\b|\blawsuit|\bsu(es|ed)\b|\bcourt\b|data breach|cyberattack|cyber incident|plunge|tumble|\bsinks?\b|slump", re.I)
NOISE = re.compile(r"insider (sold|bought)|according to a recent SEC filing|business report|market (size|report|to reach)|price target|class action|shareholder (alert|rights)|law (firm|offices)|LLP|investors? (with|who).{0,30}loss", re.I)


# ---------------------------------------------------------------------- who waits, and for what
def readers(books: dict) -> dict:
    return {k: b for k, b in books.items() if k.startswith("informed-")}


def waiting(main: dict, league: dict | None, entry: str) -> dict[str, list[str]]:
    """Stock -> the bots with news that want to buy it at `entry`. Funds need no news."""
    out: dict[str, list[str]] = {}
    for k, b in [*main["books"].items(), *(readers(league["books"]).items() if league else ())]:
        for o in b.orders:
            if o.session == entry and o.symbol not in T.FUNDS:
                out.setdefault(o.symbol, []).append(k)
    return out


def headlines(symbol: str, since: datetime) -> list[dict] | None:
    """The factual headlines about this one company, newest first. None: the source did not answer."""
    for _ in range(3):
        try:
            r = requests.get(URL, params={"q": symbol.replace(".", "-"), "newsCount": 50, "quotesCount": 0}, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            if r.ok:
                return chosen(symbol, r.json().get("news", []), since)
        except (requests.RequestException, ValueError):
            pass
    return None


def chosen(symbol: str, news: list[dict], since: datetime) -> list[dict]:
    out, seen = [], set()
    for n in sorted(news, key=lambda n: -n["providerPublishTime"]):
        at, about, title = datetime.fromtimestamp(n["providerPublishTime"], timezone.utc), n.get("relatedTickers") or [], n["title"].strip()
        if at >= since and symbol.replace(".", "-") in about and len(set(about)) <= 3 and n["publisher"] not in OPINION and FACT.search(title) and not NOISE.search(title) and title.lower() not in seen:
            seen.add(title.lower())
            out.append({"day": str(at.date()), "publisher": n["publisher"], "title": title, "link": n["link"]})
    return out[:SHOWN]


# ---------------------------------------------------------------------- every bot decides
def skips(max_sessions: int, kind: str, entry: str, when: str = "") -> bool:
    """A deal, a doubt and a setback stop everyone. An event stops only a bot that may still hold the stock on that day."""
    if kind != "event":
        return True
    last = date.max if not max_sessions else np.busday_offset(entry, max_sessions, roll="forward").astype(date)
    return date.fromisoformat(entry) <= date.fromisoformat(when) <= last


def active(verdicts: pd.DataFrame, entry: str) -> pd.DataFrame:
    if verdicts.empty:
        return verdicts
    return verdicts[(verdicts["until"] >= entry) & (verdicts["entry"] <= entry)]


def table(path: Path, columns: tuple) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str) if path.exists() else pd.DataFrame(columns=list(columns))


def verdicts_of(folder: Path) -> pd.DataFrame:
    return table(folder / "verdicts.csv", ("decided_at", "entry", "until", "symbol", "kind", "date", "why", "source"))


def apply(now: datetime, folder: Path = STATE, trader: Path = T.STATE, league: Path = G.STATE) -> list[dict]:
    """Every bot with news looks at the facts that are in force and drops or keeps its waiting purchases. A random twin that
    drops a stock takes the next one of its own draw that was read tonight and is clean, so the money does not go to SPY."""
    entry, facts, rows = str(next_open(now)), None, []
    facts = active(verdicts_of(folder), entry)
    stop = lambda b, q: next((v for v in facts[facts["symbol"] == q].itertuples() if skips(b.rules.max_sessions, v.kind, entry, v.date)), None)
    main, s = T.load(trader / "state.json"), G.load(league / "state.json")
    for k, b in main["books"].items():
        for o in list(b.orders):
            v = stop(b, o.symbol) if o.session == entry and o.symbol not in T.FUNDS else None
            if v:
                T.veto(o.symbol, v.why, v.source, now, trader)
                rows.append({"entry": entry, "bot": k, "symbol": o.symbol, "kind": v.kind, "instead": ""})
    if s:
        read = table(folder / "read.csv", ("entry", "symbols"))
        clean = set(" ".join(read[read["entry"] == entry]["symbols"]).split())
        orders = {o.symbol: o for b in s["books"].values() for o in b.orders if o.session == entry}
        for k, b in readers(s["books"]).items():
            for o in list(b.orders):
                v = stop(b, o.symbol) if o.session == entry else None
                if not v:
                    continue
                taken = b.held() | {q.symbol for q in b.orders}
                new = next((q for q in s["memo"].get("draw", {}).get(k, ()) if q in clean and q in orders and q not in taken and not stop(b, q)), "")
                b.orders.remove(o)
                if new:
                    b.orders.append(T.Order(**vars(orders[new])))
                rows.append({"entry": entry, "bot": k, "symbol": o.symbol, "kind": v.kind, "instead": new})
        if rows:
            G.save(s, league)
    append_csv(folder / "decisions.csv", rows)
    return rows


def verdict(symbol: str, kind: str, why: str, source: str, when: str, now: datetime, folder: Path = STATE, **places) -> list[dict]:
    entry = str(next_open(now))
    if kind not in KINDS:
        raise SystemExit(f"kind is one of {', '.join(KINDS)}")
    if source.isdigit() and (folder / "headlines.json").exists():       # the number of the headline in `look`
        found = json.loads((folder / "headlines.json").read_text())["found"].get(symbol, [])
        source = found[int(source) - 1]["link"] if 0 < int(source) <= len(found) else ""
    if not why.strip() or not source.startswith("http"):
        raise SystemExit("a verdict needs a fact and a link")
    if kind == "event" and not (when and date.fromisoformat(when) >= date.fromisoformat(entry)):
        raise SystemExit("an event needs its coming --date")
    read = table(folder / "read.csv", ("entry", "symbols"))
    if symbol not in " ".join(read[read["entry"] == entry]["symbols"]).split():
        raise SystemExit(f"{symbol} does not wait for the open of {entry}")
    if len(active(verdicts_of(folder), entry).query("symbol == @symbol and kind == @kind")):
        raise SystemExit(f"{symbol} already has this verdict")
    until = when if kind == "event" else str(date.fromisoformat(entry) + timedelta(days=KINDS[kind][1]))
    append_csv(folder / "verdicts.csv", [{"decided_at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "entry": entry, "until": until, "symbol": symbol, "kind": kind, "date": when if kind == "event" else "", "why": why, "source": source}])
    return apply(now, folder, **places)


def look(now: datetime, folder: Path = STATE, trader: Path = T.STATE, league: Path = G.STATE, ask=headlines, new: bool = False) -> str:
    entry = str(next_open(now))
    want = waiting(T.load(trader / "state.json"), G.load(league / "state.json"), entry)
    if new:
        return look_again(now, entry, want, folder, trader, league, ask)
    if not want:
        return f"nothing waits for the open of {entry}"
    folder.mkdir(parents=True, exist_ok=True)
    read = table(folder / "read.csv", ("entry", "looked_at", "stocks", "flagged", "failed", "symbols"))
    known, before = set(want), {}
    for r in read[read["entry"] < entry].itertuples():       # a stock that was read lately: only what is new since then
        before |= {q: r.entry for q in r.symbols.split() if q in known}
    month = now - timedelta(days=DAYS)
    since = lambda q: max(month, datetime.fromisoformat(before[q]).replace(tzinfo=timezone.utc) - timedelta(days=1)) if q in before else month
    with ThreadPoolExecutor(8) as p:
        found = dict(zip(want, p.map(lambda q: ask(q, since(q)), want)))
    failed = [q for q, h in found.items() if h is None]
    flagged = {q: h for q, h in found.items() if h}
    if not len(read[read["entry"] == entry]):
        append_csv(folder / "read.csv", [{"entry": entry, "looked_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"), "stocks": len(want), "flagged": len(flagged), "failed": len(failed), "symbols": " ".join(sorted(set(want) - set(failed)))}])
    (folder / "headlines.json").write_text(json.dumps({"entry": entry, "found": flagged}, ensure_ascii=False))      # not in git
    old = apply(now, folder, trader, league)
    L = [f"{len(want)} stocks wait for the open of {entry}; {len(flagged)} with headlines to read" + (f"; NO ANSWER for {len(failed)}: {' '.join(failed[:20])}" if failed else "")]
    L += [f"standing fact: {r['bot']} drops {r['symbol']} ({r['kind']})" for r in old]
    own = lambda q: any(k in T.SLEEVES for k in want[q])
    L += lines(flagged, want)
    L.append("MAIN bot, no suspicious headline (one search each): " + (" ".join(sorted(q for q in want if own(q) and q not in flagged)) or "none"))
    return "\n".join(L)


def lines(flagged: dict, want: dict) -> list[str]:
    L, own = [], lambda q: any(k in T.SLEEVES for k in want[q])
    for q in sorted(flagged, key=lambda q: (not own(q), q)):
        L.append(f"{q}{' MAIN' if own(q) else ''} ({len(want[q])})")
        L += [f"  {i}. {h['day'][5:]} {h['publisher']}: {h['title'][:140]}" for i, h in enumerate(flagged[q], 1)]
    return L


def look_again(now: datetime, entry: str, want: dict, folder: Path, trader: Path, league: Path, ask) -> str:
    """The second look, shortly before the open: only headlines that came out after the first one."""
    read = table(folder / "read.csv", ("entry", "looked_at", "symbols"))
    night = read[read["entry"] == entry]
    if night.empty:
        return f"NOT READY: the nightly look for the open of {entry} did not run" if want else f"nothing waits for the open of {entry}"
    known, since = set(night["symbols"].iloc[-1].split()), datetime.fromisoformat(night["looked_at"].iloc[-1])
    want = {q: k for q, k in want.items() if q in known}
    with ThreadPoolExecutor(8) as p:
        found = dict(zip(want, p.map(lambda q: ask(q, since), want)))
    failed, flagged = [q for q, h in found.items() if h is None], {q: h for q, h in found.items() if h}
    (folder / "headlines.json").write_text(json.dumps({"entry": entry, "found": flagged}, ensure_ascii=False))
    return "\n".join([f"{len(want)} stocks still wait for the open of {entry}; {len(flagged)} with headlines since {since:%Y-%m-%d %H:%M} UTC" + (f"; NO ANSWER for {len(failed)}: {' '.join(failed[:20])}" if failed else "")] + lines(flagged, want))


# ---------------------------------------------------------------------- does it help
def follow(panel, folder: Path = STATE) -> pd.DataFrame:
    """Every fact against the clean stocks that were read the same night, from the same open, up to HOLD sessions."""
    v, read, rows = verdicts_of(folder), table(folder / "read.csv", ("entry", "symbols")), []
    f = panel["factor"]
    o, c = panel["open"] * f, panel["close"] * f
    for (entry, symbol), z in v.groupby(["entry", "symbol"], sort=False):
        days = c.index[c.index >= entry][:HOLD]
        names = [q for q in " ".join(read[read["entry"] == entry]["symbols"]).split() if q in c]
        if not len(days) or symbol not in names:
            continue
        r = 100 * (c.loc[days, names].ffill().iloc[-1] / o.loc[days[0], names] - 1)
        others = r.drop([q for q in names if q in set(v[v["entry"] == entry]["symbol"])]).dropna()
        if np.isfinite(r[symbol]) and len(others):
            rows.append({"entry": entry, "symbol": symbol, "kind": z["kind"].iloc[0], "sessions": len(days), "return_pct": round(float(r[symbol]), 2), "others_pct": round(float(others.mean()), 2)})
    return pd.DataFrame(rows)


def summary(folder: Path = STATE, league: Path = G.STATE) -> dict | None:
    """The two measures of protocol 27."""
    read = table(folder / "read.csv", ("entry", "stocks", "flagged"))
    if read.empty:
        return None
    v, f = verdicts_of(folder), pd.read_csv(folder / "followed.csv") if (folder / "followed.csv").exists() else pd.DataFrame()
    out = {"read": int(read["stocks"].astype(int).iloc[-1]), "entry": read["entry"].iloc[-1], "facts": len(v), "last": [[r.symbol, KINDS[r.kind][0], r.why, r.source] for r in v.iloc[::-1].head(12).itertuples()], "gap": None, "twins": None}
    if len(f):
        out["gap"] = round(float((f["return_pct"] - f["others_pct"]).mean()), 2)
    if (league / "equity.csv").exists():
        e = pd.read_csv(league / "equity.csv", index_col="date")
        mean = lambda p: float(e[[k for k in e if k.startswith(p)]].iloc[-1].mean())
        out["twins"] = [round(100 * (mean(p) / G.CAPITAL - 1), 2) for p in ("informed-", "random-")]
    return out


def today(folder: Path = STATE, league: Path = G.STATE) -> str:
    s = summary(folder, league)
    if s is None:
        return "**ניסוי החדשות:** עוד לא התחיל."
    line = f"**ניסוי החדשות:** לקראת {s['entry']} נבדקו כותרות של {s['read']} מניות. עד היום {s['facts']} עובדות פוסלות מתוך 30 הדרושות."
    if s["twins"]:
        line += f" אקראיים עם חדשות {T.pct(s['twins'][0])}, התאומים בלי חדשות {T.pct(s['twins'][1])}."
    return line


def main(argv=None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("look", "verdict", "today"))
    ap.add_argument("symbol", nargs="?")
    ap.add_argument("kind", nargs="?")
    ap.add_argument("--why", default="")
    ap.add_argument("--source", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--new", action="store_true")
    a, now = ap.parse_args(argv), now or datetime.now(timezone.utc)
    if a.command == "verdict":
        rows = verdict(a.symbol, a.kind, a.why, a.source, a.date, now)
        print("\n".join(f"{r['bot']} drops {r['symbol']}" + (f", takes {r['instead']}" if r["instead"] else "") for r in rows) or "recorded; no bot had to change")
    else:
        print(look(now, new=a.new) if a.command == "look" else today())
    return 0


if __name__ == "__main__":
    sys.exit(main())
