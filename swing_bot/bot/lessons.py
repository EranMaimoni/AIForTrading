"""What the league has taught so far, for whoever builds the next weekly bot (protocol 33).

    python -m bot.lessons        the lessons of today, with how much each of them can be trusted

Three sources. (1) Bots that use a parameter against bots that do not: in the simulation of 2019-2026, month by month, and live, day by
day. (2) Every stock that any bot wanted: what happened 5 and 20 sessions later when a condition held and when it did not, whatever
the bot did with it. state/lessons/after.csv, filled every night. (3) The weekly bots against their twins.
A day, and not a bot or a stock, is one observation, because on one day they all move together.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import ideas as N
from . import journal as J
from . import league as G
from . import rules
from . import trader as T
from . import winners

STATE = T.ROOT / "state" / "lessons"
AHEAD, LEAST_DAYS, LEAST_BOTS = (5, 20), 60, 6
STRONG = 3.0                                  # many parameters are compared at once, so t of 2 is expected by luck alone
# name: (in words, the test on journal.facts); weekly.CONDITIONS are the same tests on the picture of the night
CONDITIONS = {
    "above200": ("מעל ממוצע 200 יום", lambda f: f["over200"] > 0), "up3": ("עלתה ב-3 חודשים", lambda f: f["quarter"] > 0), "up12": ("עלתה בשנה", lambda f: f["year"] > 0),
    "week": ("עלתה בשבוע", lambda f: f["week"] > 0), "dip": ("ירדה חזק בשבוע", lambda f: f["week"] < -1), "volume": ("מחזור פי 1.5 ב-10 ימים", lambda f: f["volume10"] >= 1.5),
    "high": ("עד 10% מהשיא השנתי", lambda f: f["peak"] >= -0.10), "calm": ("תנודתיות מתחת ל-40%", lambda f: f["vol"] < 0.40),
    "info": ("מידע על החברה מעל החציון", lambda f: (f["company"] >= 50).where(f["company"].notna())),
}


def t_of(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std() * len(x) ** 0.5) if len(x) > 2 and x.std() > 0 else float("nan")


def features() -> dict[str, set[str]]:
    """{parameter: the bots that use it}. The winners bots are left out: their lists of the past were made in hindsight."""
    books, out = G.new_books(0), {}
    for k in G.strategies(books):
        if k not in winners.BOTS:
            e = rules.explain(k, books[k].rules)
            term = k.partition("-")[2]
            for u in [*e["uses"], *([{"short": "החזקה קצרה", "medium": "החזקה בינונית", "long": "החזקה ארוכה"}[term]] if term in G.TERMS else [])]:
                out.setdefault(u, set()).add(k)
    return {u: b for u, b in out.items() if len(b) >= LEAST_BOTS}


def compare(r: pd.DataFrame, year: int) -> dict[str, tuple[float, float]]:
    """{parameter: (bots with it less bots without it, percent a year; t)} from a table of returns, a row per day or month."""
    out, every = {}, [k for k in r if k != "SPY" and k not in winners.BOTS]
    for u, bots in features().items():
        have, lack = [k for k in every if k in bots], [k for k in every if k not in bots]
        if have and lack:
            d = r[have].mean(axis=1) - r[lack].mean(axis=1)
            out[u] = round(100 * year * float(d.mean()), 1), round(t_of(d), 1)
    return out


def simulated(league: Path) -> pd.DataFrame:
    p = json.loads((league / "past.json").read_text())
    worth = pd.DataFrame({"SPY": p["spy"]} | {k: v["curve"] for k, v in p["bots"].items()}) / 100 + 1
    return worth / worth.shift(fill_value=1.0) - 1


def live(league: Path) -> pd.DataFrame:
    f = league / "equity.csv"
    if not f.exists():
        return pd.DataFrame()
    e = pd.read_csv(f).set_index("date")
    e = e[[k for k in e if not k.startswith(("random-", "informed-"))]].astype(float)
    return e / e.shift(fill_value=T.CAPITAL) - 1


def follow(panel, spy: pd.DataFrame, facts: Path = J.STATE, folder: Path = STATE) -> int:
    """Every night: what happened to the stocks of older decisions, from the next open, less the index."""
    f, out = J.read("facts", facts), folder / "after.csv"
    if not len(f):
        return 0
    done = pd.read_csv(out, keep_default_na=True, na_values=[""]) if out.exists() else pd.DataFrame(columns=["at", "symbol", *[f"after{n}" for n in AHEAD]])
    index, rows = panel.sessions, []
    o, c = panel["open"] * panel["factor"], panel["close"] * panel["factor"]
    so, sc = (spy["open"] * spy["factor"]).reindex(index), (spy["close"] * spy["factor"]).reindex(index)
    for at, g in f[~f["symbol"].isin([*N.FUNDS, *T.FUNDS])].groupby("at"):
        if pd.Timestamp(at) not in index:
            continue
        i, names = index.get_loc(pd.Timestamp(at)), [q for q in g["symbol"] if q in o.columns]
        now = pd.DataFrame({"at": at, "symbol": names})
        for n in AHEAD:
            if i + n < len(index):
                now[f"after{n}"] = (100 * (c[names].iloc[i + n] / o[names].iloc[i + 1] - sc.iloc[i + n] / so.iloc[i + 1])).round(3).values
        if f"after{AHEAD[0]}" in now:
            rows.append(now)
    if rows:
        new = pd.concat(rows).set_index(["at", "symbol"])
        all_ = new.combine_first(done.set_index(["at", "symbol"])).reset_index().reindex(columns=["at", "symbol", *[f"after{n}" for n in AHEAD]])
        folder.mkdir(parents=True, exist_ok=True)
        all_.to_csv(out, index=False)
        return len(all_)
    return len(done)


def conditions(facts: Path = J.STATE, folder: Path = STATE) -> dict[str, dict]:
    """{condition: {n: (mean difference in percent, t, nights)}}: stocks that had it less stocks of the same night that did not."""
    out, f, path = {}, J.read("facts", facts), folder / "after.csv"
    if not len(f) or not path.exists():
        return out
    a = f.merge(pd.read_csv(path), on=["at", "symbol"])
    for c in {"over200", "quarter", "year", "week", "volume10", "peak", "vol", "company"}:
        a[c] = pd.to_numeric(a[c], errors="coerce")
    for k, (_, test) in CONDITIONS.items():
        yes = test(a)
        for n in AHEAD:
            if f"after{n}" in a:
                g = a.assign(yes=yes)[a[f"after{n}"].notna() & pd.notna(yes)].groupby(["at", "yes"])[f"after{n}"].mean().unstack()
                if True in g and False in g:
                    d = (g[True] - g[False]).dropna()
                    if len(d):                                 # decisions of near nights share their days: one in n is new
                        out.setdefault(k, {})[n] = round(float(d.mean()), 2), round(t_of(d) / n ** 0.5, 1), len(d)
    return out


def trust(past: tuple | None, now: tuple | None, days: int) -> str:
    if now and days >= LEAST_DAYS and abs(now[1]) >= STRONG:
        return "חזק"
    if past and abs(past[1]) >= STRONG:
        return "חזק בסימולציה" if days < LEAST_DAYS or now and now[0] * past[0] > 0 else "נסתר בזמן אמת"
    return "רמז" if past and abs(past[1]) >= 2 else "רעש"


def summary(league: Path = G.STATE, facts: Path = J.STATE, folder: Path = STATE, weekly: Path | None = None) -> dict:
    from . import weekly as W
    r = live(league)
    past, now = compare(simulated(league), 12), compare(r, 252) if len(r) > 1 else {}
    rows = [{"name": u, "bots": len(b), "past": past.get(u), "live": now.get(u), "trust": trust(past.get(u), now.get(u), len(r))} for u, b in features().items()]
    s = W.load(weekly or W.STATE)
    return {"days": len(r), "rows": sorted(rows, key=lambda z: -abs((z["past"] or (0, 0))[1])), "conditions": {k: {"name": CONDITIONS[k][0], **{str(n): v for n, v in d.items()}} for k, d in conditions(facts, folder).items()},
            "weekly": [[k, round(100 * (v["bot"].equity / v["twin"].equity - 1), 2), round(100 * (v["bot"].equity / v["spy"] - 1), 2)] for k, v in s.items() if v["last"] >= v["start"]]}


def text(s: dict) -> str:
    n, two = s["days"], lambda v, unit: f"{v[0]:+.1f}% {unit}, t {v[1]:+.1f}" if v else "-"
    out = [f"# מה הליגה לימדה, אחרי {n} ימי מסחר", "", f"חזק = t של {STRONG:.0f} ומעלה. רעש = לא לומדים מזה כלום. עד {LEAST_DAYS} ימים בזמן אמת קובעת הסימולציה.", "",
           "| בוטים עם הפרמטר, מול בוטים בלעדיו | כמה | סימולציה 2019-2026 | בזמן אמת | אמון |", "|---|---|---|---|---|"]
    out += [f"| {r['name']} | {r['bots']} | {two(r['past'], 'לשנה')} | {two(r['live'], 'לשנה') if n >= 20 else 'מוקדם'} | {r['trust']} |" for r in s["rows"]]
    out += ["", "| מניה שבוט כלשהו רצה, כשהתנאי התקיים מול כשלא | אחרי 5 ימים | אחרי 20 ימים | לילות |", "|---|---|---|---|"]
    out += [f"| {c['name']} | {two(c.get('5'), 'מול המדד')} | {two(c.get('20'), 'מול המדד')} | {c['5'][2] if '5' in c else 0} |" for c in s["conditions"].values()] or ["| עוד אין, צריך 5 ימי מסחר אחרי ההחלטה הראשונה | | | |"]
    if s["weekly"]:
        out += ["", "| בוט שבועי | מול התאום | מול המדד |", "|---|---|---|"] + [f"| {k} | {a:+.2f}% | {b:+.2f}% |" for k, a, b in s["weekly"]]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    STATE.mkdir(parents=True, exist_ok=True)
    words = text(summary())
    (STATE / "REPORT.md").write_text(words)
    print(words)
    sys.exit(0)
