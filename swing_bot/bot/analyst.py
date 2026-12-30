"""Fourth paper book, "analyst": one company at a time, the way an investment house works.

    python -m bot.analyst facts SYMBOL [SYMBOL...]      the file on a company: five pillars, fair value, growth already in the price, red flags
    python -m bot.analyst buy|watch|reject SYMBOL --theme SECTOR --change VIEW --why THESIS --breaks ... --months N
           --bear 0.6 0.25 --base 1.4 0.5 --bull 2.0 0.25 [--flags ANSWER] --source URL --source URL --source URL
    python -m bot.analyst sell SYMBOL --why ... --source URL
    python -m bot.analyst report

The numbers are computed here; the judgement (what does the market miss, three scenarios, what would prove us wrong) is written by
the analyst and is locked in git before the purchase price is known. A scenario is a multiple of today's price at the horizon
and its probability. The rules are in ANALYST.md. Nothing is ever sent to a broker.

The consensus forecasts are for personal use: `facts` prints them, and nothing of them is written to the repository.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from .company import _published
from .prices import fetch
from .run import append_csv, last_complete_session, next_open
from .themes import CAPITAL, followed, long_view, picture, value
from .weights import methods, scored, weights
from .zacks import query

STATE = Path(__file__).resolve().parents[1] / "state" / "analyst"
SLOTS, PER_SECTOR, PER_SESSION, NO_STOP, REVIEW = 15, 4, 2, 0.0, 0.75
COST_OF_EQUITY, PAYOUT, LONG_GROWTH = 0.09, 0.35, 0.03
MIN_RETURN, MIN_BALANCE, MIN_BEAR, MAX_BEAR = 0.12, 2.0, 0.20, 0.75     # a year; gain against loss; probability and multiple of the bad case
MIN_PRICE, MIN_VOLUME = 5.0, 10e6
FIELDS = ("decided_at", "session", "action", "symbol", "theme", "event", "change", "why", "breaks", "months", "sources", "bear", "base", "bull", "flags", "fair")


# ---------------------------------------------------------------------- valuation
def fair_value(book: float, first: float, second: float, fade: int, start: float | None = None) -> float:
    """Residual income: book value plus what is earned above the cost of equity. All per share, or all relative to the price.

    Growth begins at `start` (by default the forecast for the second year, between -10% and 25%) and fades to 3% in `fade` years.
    After the fade the excess profit melts by 10% a year.
    """
    growth = start if start is not None else min(max(second / first - 1, -0.10), 0.25) if first > 0 else LONG_GROWTH
    total, held, earned, excess = book, book, first, 0.0
    for t in range(1, 16):
        if t == 2:
            earned = second
        elif t > 2:
            earned *= 1 + LONG_GROWTH + (growth - LONG_GROWTH) * min(max(1 - (t - 2) / fade, 0), 1)
        excess = earned - COST_OF_EQUITY * held if t <= max(fade, 2) else excess * 0.9
        total += excess / (1 + COST_OF_EQUITY) ** t
        held += earned * (1 - PAYOUT)
    return total + excess * 0.9 / (1 + COST_OF_EQUITY - 0.9) / (1 + COST_OF_EQUITY) ** 15


def growth_in_price(price: float, book: float, first: float, second: float, fade: int) -> float | None:
    """The starting growth that makes the fair value equal to the price; None outside -30%..80%."""
    if second <= 0:
        return None
    low, high = -0.30, 0.80
    f = lambda g: fair_value(book, first, second, fade, g) - price
    if f(low) > 0 or f(high) < 0:
        return None
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if f(mid) < 0 else (low, mid)
    return (low + high) / 2


# ---------------------------------------------------------------------- the file on a company
def statements(symbol: str, now: datetime) -> dict:
    if not symbol.replace(".", "").replace("-", "").isalnum():
        raise ValueError(f"not a symbol: {symbol}")
    tables = {"income": ("income_statement", 24), "assets": ("balance_sheet_assets", 14), "equity": ("balance_sheet_equity", 14), "debts": ("balance_sheet_liabilities", 14), "cash": ("cash_flow_statement", 0)}
    ends = ",".join(f"'{d.date()}'" for d in pd.date_range(now.date() - timedelta(days=560), now.date(), freq="ME"))      # this table answers quickly only by date
    where = lambda n: f"act_symbol='{symbol}' order by date desc limit {n}" if n else f"act_symbol='{symbol}' and period='Year' and date in ({ends})"
    get = lambda kv: (kv[0], pd.DataFrame(query(f"select * from {kv[1][0]} where {where(kv[1][1])}")))
    with ThreadPoolExecutor(3) as pool:
        out = dict(pool.map(get, tables.items()))
    for k, f in out.items():
        if len(f):
            f["date"] = pd.to_datetime(f["date"])
            for c in f.columns.difference(["date", "act_symbol", "period"]):
                f[c] = pd.to_numeric(f[c], errors="coerce")
            out[k] = f.sort_values("date")
    t = pd.Timestamp(now.date())
    for name, weeks in (("now", 0), ("before", 12)):
        days = _published("rank_score", t - timedelta(weeks=weeks, days=9), t - timedelta(weeks=weeks) + timedelta(days=1))
        rows = query(f"select period,consensus from eps_estimate where date='{days[-1].date()}' and act_symbol='{symbol}' and period in ('Current Year','Next Year')") if days else []
        out[name] = {r["period"]: float(r["consensus"]) for r in rows if r["consensus"] is not None}
    return out


def split_shares(shares: pd.Series, dates: pd.Series, splits: pd.Series) -> pd.Series:
    """Share counts in today's units. A statement published after a split may or may not count it already: the jump in the numbers decides."""
    out = shares.astype(float).copy()
    for day, ratio in splits[splits != 1].items():
        near = out[(dates > day - timedelta(days=100)) & (dates <= day + timedelta(days=100))]
        jump = near[(near / near.shift(1) / ratio).between(0.8, 1.25)].index
        out[out.index < jump[0] if len(jump) else dates < day] *= ratio
    return out


def measure(s: dict, price: float, today: date, splits: pd.Series | None = None) -> dict:
    """The numbers an analyst looks at first. `None` where the data does not allow an answer."""
    q = s["income"][s["income"]["period"] == "Quarter"].reset_index(drop=True) if len(s["income"]) else pd.DataFrame()
    if len(q) < 8:
        return {}
    if splits is not None:
        q["average_shares"] = split_shares(q["average_shares"], q["date"], splits)
    last = lambda k: (lambda f: f[f["period"] == "Quarter"].iloc[-1] if len(f) and (f["period"] == "Quarter").any() else pd.Series(dtype=float))(s[k])
    old = lambda k: (lambda f: f.iloc[-5] if len(f) >= 5 else pd.Series(dtype=float))(s[k][s[k]["period"] == "Quarter"] if len(s[k]) else pd.DataFrame())
    num = lambda r, *names: float(sum(r.get(n, 0) or 0 for n in names if pd.notna(r.get(n, 0))))
    part = lambda a, b: a / b if b and b > 0 and pd.notna(a) else None
    ttm, before = q.iloc[-4:].sum(numeric_only=True), q.iloc[-8:-4].sum(numeric_only=True)
    op, shares = "income_after_depreciation_and_amortization", q["average_shares"].iloc[-1]
    A, E, L = last("assets"), last("equity"), last("debts")
    debt, cash, equity = num(L, "long_term_debt", "current_portion_long_term_debt", "notes_payable"), num(A, "cash_and_equivalents"), num(E, "total_equity")
    year = s["cash"][s["cash"]["period"] == "Year"].iloc[-1] if len(s["cash"]) and (s["cash"]["period"] == "Year").any() else None
    free = num(year, "net_cash_from_operating_activities", "property_and_equipment") if year is not None else None
    cap = price * shares
    m = {"quarter": q["date"].iloc[-1].date(), "cap": cap,
         "growth": [part(q["sales"].iloc[i] - q["sales"].iloc[i - 4], q["sales"].iloc[i - 4]) for i in range(-4, 0)],
         "gross": part(ttm["gross_profit"], ttm["sales"]), "margin": part(ttm[op], ttm["sales"]), "margin_before": part(before[op], before["sales"]),
         "roic": part(ttm[op] * 0.79, equity + debt - cash), "free_yield": part(free, cap) if free is not None else None,
         "cash_quality": part(num(year, "net_cash_from_operating_activities"), num(year, "net_income")) if year is not None else None,
         "shares": part(shares, q["average_shares"].iloc[-5]), "net_debt": debt - cash, "debt_years": part(debt - cash, ttm[op]) if debt > cash else 0.0,
         "book": equity / shares, "receivables": part(num(A, "receivables"), num(old("assets"), "receivables")), "inventory": part(num(A, "inventories"), num(old("assets"), "inventories"))}
    m["loss"] = ttm[op] <= 0
    e1, e2 = s["now"].get("Current Year"), s["now"].get("Next Year")
    r = m["roic"]
    m["fade"] = 5 if m["loss"] else 15 if r is None or r > 0.20 else 10 if r > 0.10 else 5     # little capital and a profit is a high return
    if e1 is not None and e2 is not None:
        m |= {"e1": e1, "e2": e2, "pe": part(price, e2), "fair": fair_value(m["book"], e1, e2, m["fade"]) / price, "priced": growth_in_price(price, m["book"], e1, e2, m["fade"])}
        b = s["before"].get("Next Year")
        m["revision"] = (e2 - b) / abs(b) if b else None
    m["flags"] = flags(m, today)
    return m


def flags(m: dict, today: date) -> list[str]:
    """What must be explained before a purchase."""
    sales = m["growth"][-1]
    test = [((today - m["quarter"]).days > 135, f"last statement is of {m['quarter']}: late filing or missing data"),
            (m["loss"], "operating loss in the last 12 months"),
            (m["free_yield"] is not None and m["free_yield"] < 0, "negative free cash flow in the last fiscal year"),
            (m["cash_quality"] is not None and m["cash_quality"] < 0.8, f"cash is only {m['cash_quality'] or 0:.0%} of the reported profit"),
            (m["shares"] is not None and m["shares"] > 1.05, f"{(m['shares'] or 1) - 1:.0%} more shares in a year"),
            (m["debt_years"] is not None and m["debt_years"] > 4, f"net debt is {m['debt_years'] or 0:.1f} years of operating profit"),
            (sales is not None and m["receivables"] is not None and m["receivables"] - 1 > sales + 0.15, "receivables grow much faster than sales"),
            (sales is not None and m["inventory"] is not None and m["inventory"] - 1 > sales + 0.25, "inventory grows much faster than sales"),
            (m.get("revision") is not None and m["revision"] < -0.10, f"next year's forecast was cut by {-(m.get('revision') or 0):.0%} in 12 weeks"),
            (sales is not None and sales < -0.05, f"sales fell {-(sales or 0):.0%} in the last quarter"),
            (m["margin"] is not None and m["margin_before"] is not None and m["margin"] < m["margin_before"] - 0.03, "operating margin fell by more than 3 points")]
    return [text for bad, text in test if bad]


def dossier(symbol: str, now: datetime, spy: pd.DataFrame) -> tuple[dict, str]:
    bars = fetch(symbol, str(now.date() - timedelta(days=1500)), str(last_complete_session(now)))
    if bars is None or bars.empty:
        return {}, f"{symbol}: no price"
    price = float(bars["close"].iloc[-1])
    m = measure(statements(symbol, now), price, now.date(), bars["split"])
    if not m:
        return {}, f"{symbol}: fewer than 8 quarters of statements"
    pc = lambda x, sign="+": "?" if x is None else f"{x:{sign}.0%}"
    v = picture(bars, spy)
    L = [f"=== {symbol}  price {price:,.2f}  value {m['cap'] / 1e9:,.1f}B  statements to {m['quarter']}",
         f"business   sales growth by quarter {' '.join(pc(g) for g in m['growth'])} | gross margin {pc(m['gross'], '')} | operating margin {pc(m['margin'], '')} (a year ago {pc(m['margin_before'], '')}) | return on capital {pc(m['roic'], '')}",
         f"cash       free cash flow / price {pc(m['free_yield'], '')} | cash / profit {'?' if m['cash_quality'] is None else format(m['cash_quality'], '.1f')} | shares {pc((m['shares'] or 1) - 1)} | net debt {m['net_debt'] / 1e9:,.1f}B"]
    if "fair" in m:
        L.append(f"price      P/E on next year {'?' if m['pe'] is None else format(m['pe'], '.0f')} | forecast growth {pc(m['e2'] / m['e1'] - 1) if m['e1'] > 0 else '?'} | forecast change in 12 weeks {pc(m['revision'])} | fair value / price {m['fair']:.2f} | growth already in the price {pc(m['priced'])} fading over {m['fade']} years")
    L += [f"chart      from the high {v['high']:+.0%} | 63 days against SPY {v['d63']:+.0%} | {long_view(bars)}", "red flags  " + ("; ".join(m["flags"]) or "none")]
    return m | {"price": price, "bars": bars}, "\n".join(L)


# ---------------------------------------------------------------------- decisions
def outlook(r: dict) -> tuple[float, float]:
    """(expected return a year, probability-weighted gain divided by loss) of the three scenarios."""
    cases = [tuple(map(float, str(r[k]).split(":"))) for k in ("bear", "base", "bull")]
    mean = sum(m * p for m, p in cases)
    loss = sum((1 - m) * p for m, p in cases if m < 1)
    gain = sum((m - 1) * p for m, p in cases if m > 1)
    return mean ** (12 / int(r["months"])) - 1, gain / loss if loss else float("inf")


def check(r: dict, m: dict, ideas: list[dict], book: dict, today: date) -> list[str]:
    bad = [f"missing: {k}" for k in ("theme", "change", "why", "breaks") if not r[k].strip()]
    links = [u for u in r["sources"].split() if u.startswith("http")]
    if len(set(links)) < 3 or len({urlparse(u).netloc.removeprefix("www.") for u in links}) < 2:
        bad.append("three sources from at least two sites are needed")
    if not 12 <= int(r["months"] or 0) <= 36:
        return bad + ["the horizon must be 12 to 36 months"]
    if not all(r[k] for k in ("bear", "base", "bull")):
        return bad + ["three scenarios are needed"]
    (low, p1), (mid, p2), (high, p3) = [tuple(map(float, r[k].split(":"))) for k in ("bear", "base", "bull")]
    if not low < mid < high or min(p1, p2, p3) <= 0 or abs(p1 + p2 + p3 - 1) > 0.001:
        bad.append("scenarios must rise from bear to bull and their probabilities add up to 1")
    if p1 < MIN_BEAR or not 0 <= low <= MAX_BEAR:
        bad.append(f"the bad case needs a probability of {MIN_BEAR:.0%} at least and a loss of {1 - MAX_BEAR:.0%} at least")
    if not m:
        return bad + ["no statements or no price"]
    if m["price"] < MIN_PRICE or m["bars"]["dollar_volume"].tail(60).median() < MIN_VOLUME:
        bad.append("price or trading volume too low")
    if r["action"] != "buy" or bad:
        return bad
    if m["flags"] and not r["flags"].strip():
        bad.append("red flags without an answer: " + "; ".join(m["flags"]))
    year, balance = outlook(r)
    if year < MIN_RETURN:
        bad.append(f"expected return {year:.0%} a year, {MIN_RETURN:.0%} needed")
    if balance < MIN_BALANCE:
        bad.append(f"gain against loss {balance:.1f}, {MIN_BALANCE:.0f} needed")
    sold = {x["symbol"] for x in ideas if x["action"] == "sell" and x["session"] >= r["session"]}
    active = [p for p in book["open"].values() if p["symbol"] not in sold and not p["leaving"]] + [x for x in ideas if x["action"] == "buy" and x["session"] > (book["days"][-1]["session"] if book["days"] else "")]
    if any(p["symbol"] == r["symbol"] for p in active):
        bad.append("already in the book")
    if len(active) >= SLOTS:
        bad.append(f"the book is full ({SLOTS})")
    if sum(p["theme"] == r["theme"] for p in active) >= PER_SECTOR:
        bad.append(f"already {PER_SECTOR} companies in this sector")
    if sum(x["action"] == "buy" and x["session"] == r["session"] for x in ideas) >= PER_SESSION:
        bad.append(f"at most {PER_SESSION} purchases per session")
    return bad


NAMES = {"buy": "קנייה", "watch": "מעקב", "reject": "נדחתה", "sell": "מכירה"}


def render(ideas, marks, spy, book) -> str:
    pct = lambda x: f"\u200e{100 * x:+.1f}%"
    clean = lambda s: str(s).replace("|", "/").replace("\n", " ")
    L = ["# תיק האנליסט - נייר בלבד", ""]
    if book["days"]:
        d = book["days"][-1]
        L += [f"נכון לסגירה של {d['session']}", "", "| | שווי | תשואה |", "|---|---|---|", f"| **תיק האנליסט** | {d['value']:,.0f}$ | {pct(d['value'] / CAPITAL - 1)} |", f"| SPY | {d['SPY']:,.0f}$ | {pct(d['SPY'] / CAPITAL - 1)} |", ""]
    else:
        L += ["התיק מתחיל בפתיחה הבאה. הכסף ב-SPY עד שיש קנייה.", ""]
    if book.get("stale"):
        L += [f"**אין מחיר חדש:** {', '.join(book['stale'])}", ""]
    if book["failed"]:
        L += [f"**לא נקנו, לא היה מחיר בפתיחה:** {', '.join(book['failed'])}", ""]
    if book["open"]:
        L += ["## מוחזקות", "", "| מניה | תוצאה | SPY באותו זמן | עד | מה ישבור את התזה |", "|---|---|---|---|---|"]
        L += [f"| **{p['symbol']}**{' (לבדוק מחדש)' if p['ratio'] <= REVIEW else ''} | {pct(p['ratio'] - 1)} | {pct(p['spy'] - 1)} | {p['until']} | {clean(p['breaks'])} |" for p in book["open"].values()] + [""]
    if book["closed"]:
        L += ["## נמכרו", "", "| מניה | תוצאה | SPY באותו זמן | יצאה | סיבה |", "|---|---|---|---|---|"]
        L += [f"| {p['symbol']} | {pct(p['ratio'] - 1)} | {pct(p['spy'] - 1)} | {p['left']} | {'התזה השתנתה' if p['reason'] == 'sold' else 'נגמר הזמן'} |" for p in book["closed"]] + [""]
    L += ["## האם הניתוח שווה משהו?", "", "| החלטה | כמות | ממוצע מול SPY |", "|---|---|---|"]
    for a in ("buy", "watch", "reject"):
        x = followed(ideas, marks, spy, a)
        L.append(f"| {NAMES[a]} | {len(x)} | {pct(sum(x) / len(x)) if x else '-'} |")
    L += ["", "עד 30 ניתוחים ושנתיים של מעקב, אין כאן מסקנה.", "", "## ניתוחים", ""]
    for r in ideas[::-1]:
        L += [f"### {r['symbol']} - {NAMES[r['action']]}, {r['decided_at'][:10]}", ""]
        L += [f"- **{t}:** {clean(r[k])}" for t, k in (("מה השוק חושב ומה אנחנו חושבים", "change"), ("התזה", "why"), ("דגלים אדומים", "flags"), ("מה ישבור את זה", "breaks")) if r[k]]
        if r["bear"] and r["action"] != "sell":
            year, balance = outlook(r)
            L += ["", f"| תרחיש ל-{r['months']} חודשים | מחיר מול היום | סיכוי |", "|---|---|---|"] + [f"| {n} | {pct(float(r[k].split(':')[0]) - 1)} | {float(r[k].split(':')[1]):.0%} |" for n, k in (("רע", "bear"), ("בסיס", "base"), ("טוב", "bull"))]
            L += ["", f"- **תוחלת:** {pct(year)} לשנה. רווח מול הפסד: {balance:.1f}. שווי הוגן במודל: {r['fair']} מהמחיר."]
        L += ["- **מקורות:** " + ", ".join(f"[{urlparse(u).netloc.removeprefix('www.')}]({u})" for u in r["sources"].split()), ""]
    return "\n".join(L)


ROLE_NAMES = {"accountant": "רואה החשבון", "valuer": "מעריך השווי", "industry": "מומחה הענף", "skeptic": "הספקן", "expectations": "אנליסט הציפיות", "technical": "המנתח הטכני", "social": "מומחה הרשתות"}


def ballots(state: Path, marks: dict, spy: pd.DataFrame) -> str:
    """The weights of the committee now, and its votes (bot/committee.py), newest first."""
    path = state / "votes.csv"
    if not path.exists():
        return ""
    votes = pd.read_csv(path, dtype=str)
    rows = scored(votes.to_dict("records"), marks, spy)
    w = weights(rows, ROLE_NAMES)
    L = ["", "## משקל כל חבר בוועדה", "", "| סוכן | משקל | הצבעות שנמדדו | דיוק מול שאר הוועדה |", "|---|---|---|---|"]
    for role, name in ROLE_NAMES.items():
        mine = [x["edge"] for x in rows if x["role"] == role]
        L.append(f"| {name} | {w[role]:.2f} | {len(mine)} | {f'{sum(mine) / len(mine):+.3f}' if mine else '-'} |")
    L += ["", "כולם מתחילים ב-1. דיוק חיובי: הסיכויים שנתן היו קרובים יותר למה שקרה.", ""]
    ways = pd.DataFrame(methods(votes.to_dict("records"), rows))
    L += ["## אותן הצבעות, שלוש שיטות ספירה", "", "| שיטה | קנייה / מעקב / דחייה | הצבעות שנמדדו | טעות ממוצעת (נמוך = טוב) |", "|---|---|---|---|"]
    for method, name in (("equal", "בלי משקלים"), ("learned", "משקלים דינמיים (קובעת)"), ("fixed", "משקלים קבועים")):
        x = ways[ways["method"] == method]
        done = x["loss"].dropna().astype(float)
        L.append(f"| {name} | {' / '.join(str((x['vote'] == k).sum()) for k in ('buy', 'watch', 'reject'))} | {len(done)} | {f'{done.mean():.3f}' if len(done) else '-'} |")
    L += ["", "הטלת מטבע נותנת טעות של 0.250. בבדיקה על העבר אף שיטה לא הייתה טובה באופן מוכח (פרוטוקול 17).", "", "## הצבעות הוועדה", ""]
    for (when, symbol), v in sorted(votes.groupby(["decided_at", "symbol"]), reverse=True):
        k = v["weight"].astype(float)
        note = " (היה רוב לקנייה, אבל וטו או תוחלת נמוכה מדי עצרו אותה)" if len(v) > 1 and k[v["vote"] == "buy"].sum() > k.sum() / 2 and v["decision"].iloc[0] != "buy" else ""
        L += [f"### {symbol}, {when[:10]}: {NAMES[v['decision'].iloc[0]]}{note}", "", "| סוכן | משקל | הצבעה | סיכוי לנצח את SPY ב-3 שנים |", "|---|---|---|---|"]
        L += [f"| {ROLE_NAMES[r.role]} | {float(r.weight):.2f} | {NAMES[r.vote]}{' + וטו' if r.veto == 'True' else ''} | {float(r.beats_spy):.0%} |" for r in v.itertuples()] + [""]
    return "\n".join(L)


def main(argv=None, state: Path = STATE, now: datetime | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("report", "facts", "buy", "watch", "reject", "sell"))
    p.add_argument("what", nargs="*", default=[])
    for name in ("theme", "change", "why", "breaks", "flags"):
        p.add_argument(f"--{name}", default="")
    for name in ("bear", "base", "bull"):
        p.add_argument(f"--{name}", nargs=2, type=float, metavar=("MULTIPLE", "PROBABILITY"))
    p.add_argument("--months", type=int, default=36)
    p.add_argument("--source", action="append", default=[])
    a, now = p.parse_args(argv), now or datetime.now(timezone.utc)
    if a.command == "facts":
        spy = fetch("SPY", str(now.date() - timedelta(days=400)), str(last_complete_session(now)))
        for s in a.what:
            print(dossier(s.upper(), now, spy)[1], "\n")
        return 0
    ideas, marks, spy, book = value(state, now, SLOTS, NO_STOP)
    if a.command != "report":
        if len(a.what) != 1:
            print("REFUSED: one symbol at a time")
            return 1
        symbol = a.what[0].upper()
        case = lambda x: f"{x[0]:g}:{x[1]:g}" if x else ""
        r = dict(zip(FIELDS, (now.isoformat(timespec="seconds"), str(next_open(now)), a.command, symbol, a.theme, str(now.date()), a.change, a.why, a.breaks, a.months if a.command != "sell" else "", " ".join(a.source), case(a.bear), case(a.base), case(a.bull), a.flags, "")))
        if a.command == "sell":
            bad = [] if any(x["symbol"] == symbol for x in book["open"].values()) else ["not in the book"]
            bad += [] if a.why and a.source else ["a reason and a source are needed"]
        else:
            m, text = dossier(symbol, now, spy)
            print(text)
            r["fair"] = f"{m['fair']:.2f}" if "fair" in m else ""
            bad = check(r, m, ideas, book, now.date())
        if bad:
            print("REFUSED:", "; ".join(bad))
            return 1
        append_csv(state / "ideas.csv", [r])
        ideas.append({k: str(v) for k, v in r.items()})
        print("written:", a.command, symbol, "for the open of", r["session"])
    (state / "REPORT.md").write_text(render(ideas, marks, spy, book) + ballots(state, marks, spy))
    print("book", book["days"][-1] if book["days"] else "starts at the next open", "| open:", ", ".join(f"{x['symbol']} {x['ratio'] - 1:+.1%}" for x in book["open"].values()) or "none", "| stale:", book["stale"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
