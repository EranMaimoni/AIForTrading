"""The data of the report page: the trades of the main bot, the league, and a tab with the rules of every bot.

`python -m bot.page` writes state/page/report.json next to index.html. The page itself is private and is published by hand
or by the nightly task; nothing here is sent anywhere.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import league as G
from . import journal, learners, metrics, news, weekly, yardsticks
from . import trader as T
from .rules import explain, exits

HERE = T.ROOT / "state" / "page"
FAMILY = {"price": "לפי מחיר", "company": "לפי מידע על החברה", "both": "מידע ומחיר יחד", "funds": "קרנות", "new": "רעיונות חדשים"}


def family(bot: str) -> str:
    way = bot.partition("-")[0]
    return "new" if way in G.IDEAS else "funds" if way in G.FUND_BOTS else "both" if way in ("company_trend", "company_dip") else "company" if G.WAYS[way][2] else "price"


def csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame()


def account(b: T.Sleeve, trades: pd.DataFrame, why: tuple[dict, dict]) -> dict:
    """What a bot holds, what it waits to buy, and its last trades, each with the reason that the journal kept."""
    bought, sold = why
    mine = trades[trades["book"] == b.name].iloc[::-1] if len(trades) else trades
    return {"held": [[p.symbol, p.entry_session, round(p.entry_price, 2), round(100 * (p.last_close / p.entry_price - 1), 1), T.WHY.get(p.exit_reason, "") if p.exit_reason else "", bought.get((b.name, p.symbol, p.entry_session), "")] for p in b.positions],
            "wait": [[o.symbol, bought.get((b.name, o.symbol, o.session), "")] for o in b.orders],
            "closed": [[t.symbol, t.entry, t.exit, round(float(t.return_pct), 1), T.WHY[t.reason], bought.get((b.name, t.symbol, t.entry), ""), sold.get((b.name, t.symbol, t.entry), "")] for t in mine.head(15).itertuples()], "count": len(mine),
            "won": int((mine["return_pct"].astype(float) > 0).sum()) if len(mine) else 0}


def build(trader: Path = T.STATE, league: Path = G.STATE) -> dict:
    m, s = T.load(trader / "state.json"), G.load(league / "state.json")
    past = json.loads((league / "past.json").read_text())
    e, tr = csv(trader / "equity.csv"), csv(trader / "trades.csv")
    grow = lambda v: [round(100 * (x / T.CAPITAL - 1), 2) for x in v]
    why = journal.reasons(trader.parent / "journal")
    names, bills = T.FUNDS, m.get("bills", 0.0)
    risk = lambda v, spy, t: metrics.measures(v, spy, T.CAPITAL, bills) | metrics.trades(t["return_pct"] if len(t) else [])
    main = {"dates": list(e["date"]) if len(e) else [], "bot": grow(e["trader"]) if len(e) else [], "spy": grow(e["spy"]) if len(e) else [],
            "parts": [{"label": spec["label"], "slots": spec["rules"].slots, "share": spec["share"], "sells": exits(spec["rules"])} | account(m["books"][k], tr, why) for k, spec in T.SLEEVES.items()]}
    yard = lambda dates: {k: grow(yardsticks.worth(k, list(dates))) for k in yardsticks.FUNDS}
    main["yard"] = yard(main["dates"])
    main["risk"] = [risk(e["trader"], e["spy"], tr), risk(e["spy"], e["spy"], [])] if len(e) else None
    day = m["last_session"]
    main["day"] = day
    held = [(k, p) for k, b in m["books"].items() for p in b.positions]
    main["today"] = [["קנייה", p.symbol, T.SLEEVES[k]["label"], round(p.entry_price, 2), round(p.shares * p.entry_price), None, None, why[0].get((k, p.symbol, day), "")] for k, p in held if p.entry_session == day]
    for t in tr[(tr["exit"] == day) | (tr["entry"] == day)].itertuples() if len(tr) else ():
        if t.entry == day:
            main["today"].append(["קנייה", t.symbol, T.SLEEVES[t.book]["label"], round(float(t.entry_price), 2), round(float(t.shares) * float(t.entry_price)), None, None, why[0].get((t.book, t.symbol, t.entry), "")])
        if t.exit == day:
            main["today"].append([f"מכירה, {T.WHY[t.reason]}", t.symbol, T.SLEEVES[t.book]["label"], round(float(t.exit_price), 2), round(float(t.shares) * float(t.exit_price)), round(float(t.return_pct), 1), round(float(t.pnl)), why[1].get((t.book, t.symbol, t.entry), "")])

    books = s["books"] if s else G.new_books()
    le, lt = csv(league / "equity.csv"), csv(league / "trades.csv")
    bots = []
    for k in G.strategies(books):
        b = books[k]
        bots.append({"id": k, "name": G.label(k), "family": family(k), **explain(k, b.rules), "live": grow(le[k]) if len(le) else [], **account(b, lt, why), "risk": risk(le[k], le["SPY"], lt[lt["book"] == k] if len(lt) else lt) if len(le) else None, "past": past["bots"][k]})
        if k in learners.RULES and s:
            bots[-1]["now"] = learners.words(max(s["memo"].get("learned", {}).get(k, {}).items(), default=("", []))[1], G.label)
    lucky = [k for k in le if k.startswith("random-")]
    luck = {"best": grow(le[lucky].max(axis=1)), "middle": grow(le[lucky].median(axis=1))} if len(le) else {"best": [], "middle": []}
    symbols = {x[0] for b in bots for x in b["held"]} | {x[0] for b in bots for x in b["wait"]} | {p.symbol for _, p in held}
    made = weekly.page(trader.parent / "weekly")
    for b in made["bots"]:
        b["yard"] = yard(b["dates"])
    yards = []
    for k, name in yardsticks.FUNDS.items():
        live, old = yardsticks.worth(k, list(le["date"])) if len(le) else [], yardsticks.months(k, past["months"])
        v = old[0] if old else None
        yards.append({"id": k, "name": name, "live": grow(live), "risk": risk(pd.Series(live), le["SPY"], []) if live else None, "past": old[1] if old else [],
                      "year": round(float(100 * ((v.iloc[-1] / T.CAPITAL) ** (252 / len(v)) - 1)), 1) if old else None, "past_risk": metrics.measures(v, v, T.CAPITAL, past.get("bills", 2.8)) if old else None})
    return {"yards": yards, "day": s["last_session"] if s else day, "main": main, "dates": list(le["date"]) if len(le) else [], "spy": grow(le["SPY"]) if len(le) else [], "luck": luck, "random": len(lucky) or G.RANDOM // 2, "news": news.summary(), "weekly": made,
            "families": FAMILY, "bots": bots, "funds": {k: v for k, v in names.items() if k in symbols},
            "past": {k: past[k] for k in ("months", "spy", "spy_year", "spy_fall", "spy_risk", "main", "random")}, "spy_risk": risk(le["SPY"], le["SPY"], []) if len(le) else None,
            "mixes": json.loads((league / "combinations.json").read_text()) if (league / "combinations.json").exists() else None}


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    out = HERE / "report.json"
    out.write_text(json.dumps(build(), ensure_ascii=False, separators=(",", ":")))
    print("page:", out, out.stat().st_size // 1024, "KB")
