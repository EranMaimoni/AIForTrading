"""Weekly run of the paper bot:  python -m bot.run

1. replays every session since the last run (entries at the open, stops and targets day by day);
2. once a week scans the whole market, lets the dynamic strategy learn again, updates stops and
   writes the orders of both strategies for the next open;
3. appends to the ledger and rewrites the report.

Orders are always dated to the first open AFTER the moment of the decision, so a late run can
never use a price that was already known. Nothing is ever sent to a broker.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import company, dynamic, report, strategy, zacks
from .broker import Book, Order, Rules
from .indicators import snapshot
from .prices import load_panel
from .us_calendar import decision_session, is_session, next_session

ROOT = Path(__file__).resolve().parents[1]
NEW_YORK = ZoneInfo("America/New_York")
HISTORY_DAYS = 460            # calendar days: 253 sessions, the 20 that a past week needs to be learned, and a reserve
LIST_DAYS = 75                # calendar days of ranking lists: this week's, and those of the weeks being learned
READY = time(16, 30)          # daily bars are treated as final half an hour after the close
OPEN = time(9, 30)


def last_complete_session(now: datetime):
    ny = now.astimezone(NEW_YORK)
    d = ny.date()
    if not (is_session(d) and ny.time() >= READY):
        d -= timedelta(days=1)
        while not is_session(d):
            d -= timedelta(days=1)
    return d


def next_open(now: datetime):
    ny = now.astimezone(NEW_YORK)
    if is_session(ny.date()) and ny.time() < OPEN:
        return ny.date()
    return next_session(ny.date())


def week_of(d) -> str:
    y, w, _ = pd.Timestamp(d).isocalendar()
    return f"{y}-W{w:02d}"


def new_state(cfg: dict) -> dict:
    rules = Rules(**cfg["rules"], commission=cfg["costs"]["commission"])
    own = {name: Rules(**cfg["rules"] | spec.get("rules", {}), commission=cfg["costs"]["commission"]) for name, spec in cfg["books"].items()}
    names = list(own) + [f"{g}-{k:03d}" for g, spec in cfg["groups"].items() for k in range(1, spec["count"] + 1)]
    return {
        "version": cfg["version"], "last_session": None, "last_decision_week": None, "decisions": 0,
        "late_decisions": 0, "weeks_without_list": 0, "benchmark": None, "group_trades": {}, "learned": None,
        "books": [Book(name, float(cfg["capital"]), own.get(name, rules)).to_dict() for name in names],
    }


def append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def check_data(panel, spy, failed, wanted: int, last) -> None:
    """Refuse to trade on broken data."""
    if spy.index[-1].date() != last:
        raise RuntimeError(f"no benchmark bar for {last}; the last one is {spy.index[-1].date()}")
    fresh = int(panel["close"].iloc[-1].notna().sum())
    if len(failed) > 0.03 * wanted or fresh < 0.75 * wanted:
        raise RuntimeError(f"only {fresh} of {wanted} stocks have a bar for {last} ({len(failed)} downloads failed)")


def mark_benchmarks(state: dict, cfg: dict, spy: pd.DataFrame, session) -> dict | None:
    """Two simple rivals: SPY bought once and held, and SPY held only while it is above its 200-day average."""
    b = state["benchmark"]
    if not b:
        return None
    row, day, rate = spy.loc[session], str(session.date()), cfg["costs"]["tiers"][0][1]
    out = {}
    for name, a in b.items():
        a["shares"] *= row["split"] * (1 + row["dividend"] / row["close"])
        order = a["order"]
        if order and order["session"] <= day:
            if order["hold"] and not a["shares"]:
                a["shares"], a["cash"] = a["cash"] * (1 - rate) / row["open"], 0.0
            elif not order["hold"] and a["shares"]:
                a["shares"], a["cash"] = 0.0, a["shares"] * row["open"] * (1 - rate)
            a["order"] = None
        out[name] = a["cash"] + a["shares"] * row["close"]
    return out


def replay(state: dict, books: list[Book], cfg: dict, panel, spy) -> tuple[list[dict], list[dict]]:
    """Process all sessions after the last one already in the ledger."""
    trades, equity = [], []
    done = state["last_session"]
    for session in panel.sessions:
        day = str(session.date())
        if done is None or day <= done:
            continue
        for b in books:
            closed = b.process(day, lambda s: panel.bar(s, session))
            if b.name in cfg["books"]:
                trades += closed
            else:
                stats = state["group_trades"].setdefault(b.name.split("-")[0], {"n": 0, "wins": 0, "sum_return_pct": 0.0})
                stats["n"] += len(closed)
                stats["wins"] += sum(t["return_pct"] > 0 for t in closed)
                stats["sum_return_pct"] = round(stats["sum_return_pct"] + sum(t["return_pct"] for t in closed), 3)
        bench = mark_benchmarks(state, cfg, spy, session)
        if bench is not None:
            own = {b.name: b.equity for b in books if b.name in cfg["books"]}
            rnd = np.array([b.equity for b in books if b.name.startswith("random-")])
            row = {"date": day} | {k: round(v, 2) for k, v in (own | bench).items()}
            row |= {f"random_p{q}": round(float(np.percentile(rnd, q)), 2) for q in (5, 25, 50, 75, 95)}
            row |= {f"{k}_beats_random_pct": round(100 * float(np.mean(v > rnd)), 1) for k, v in own.items()}
            equity.append(row)
        state["last_session"] = day
    return trades, equity


def decide(state: dict, books: list[Book], cfg: dict, panel, spy, now: datetime, last, names: dict, memory) -> tuple[list[dict], list[dict]]:
    """The weekly decision: maintenance of open positions, then new orders for the next open.

    Returns the rows for the decision log and the past weeks that the dynamic strategy learned now."""
    snap = snapshot(panel, last, cfg)
    entry = str(next_open(now))
    lists = zacks.snapshots(last, LIST_DAYS)                     # only lists dated before the decision day
    try:
        facts = company.download(last)
    except ConnectionError as e:
        facts = None
        print(e)
    known = company.score(dynamic.Market(panel, spy, cfg["universe"]["min_price"]), last, facts, panel.values["split"])
    snap["company_score"] = known.reindex(snap.index)
    if known.empty:
        state["weeks_without_list"] += 1
        print("no fresh company information: the information strategy neither buys nor sells by score this week")
    scores, learned, info = dynamic.score(panel, spy, last, lambda day: zacks.newest(lists, day)[1], memory, cfg["universe"]["min_price"])
    snap["dynamic_score"] = scores.reindex(snap.index)
    state["learned"] = info
    atr = snap["atr"].where(snap["traded"])
    stamp = now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    rows = []
    for b in books:
        spec = cfg["books"].get(b.name)
        keep = set(known.index[: spec["keep"]]) if spec and spec.get("keep") and len(known) else None
        b.maintain(lambda s: float(atr.get(s, np.nan)) if atr.get(s, np.nan) > 0 else None, keep)
        if spec is not None:
            order = strategy.ranked(snap, spec)
        else:
            group, number = b.name.split("-")
            order = strategy.shuffled(snap, cfg["groups"][group]["pool"], int(number), str(last))
        held = b.held()
        picks = [s for s in order if s not in held][: max(0, b.free_slots())]
        for s in picks:
            x = snap.loc[s]
            b.orders.append(Order(s, entry, float(x.atr), float(x.cost), float(x.price), stamp))
            if spec is not None:
                rows.append({
                    "decided_at": stamp, "data_session": str(last), "entry_session": entry, "book": b.name,
                    "symbol": s, "name": names.get(s, ""), "ref_price": round(float(x.price), 4), "atr": round(float(x.atr), 4),
                    "liquidity_rank": int(x.liquidity_rank), "eligible": len(order),
                    "stocks_scanned": int(snap["traded"].sum()), "liquid": int(snap["liquid"].sum()),
                    "ranking_date": str(facts.day.date()) if facts is not None else "",
                })
    state["late_decisions"] += state["decisions"] > 0 and entry != str(next_session(last))   # the first run starts whenever it starts
    state["decisions"] += 1
    state["last_decision_week"] = week_of(last)
    if state["benchmark"] is None:
        state["benchmark"] = {k: {"cash": float(cfg["capital"]), "shares": 0.0, "order": {"session": entry, "hold": True}} for k in ("SPY", "SPY_trend")}
    level = (spy["close"] * spy["factor"]).tail(cfg["trend_sessions"])
    state["benchmark"]["SPY_trend"]["order"] = {"session": entry, "hold": bool(level.iloc[-1] > level.mean())}
    return rows, learned


def run(now: datetime, state_dir: Path, cfg: dict, universe: pd.DataFrame, workers: int = 6) -> dict:
    path = state_dir / "state.json"
    state = json.loads(path.read_text()) if path.exists() else new_state(cfg)
    if state["version"] != cfg["version"]:
        raise RuntimeError("the frozen configuration changed; start a new state directory for a new version")
    books = [Book.from_dict(b) for b in state["books"]]
    last = last_complete_session(now)
    if state["last_session"] is None:
        state["last_session"] = str(last)          # the ledger starts today; the past is not replayed
    names = dict(zip(universe["symbol"], universe["name"]))
    wanted = sorted(set(names) | set().union(*(b.held() for b in books)))
    start = min(pd.Timestamp(last), pd.Timestamp(state["last_session"])) - pd.Timedelta(days=HISTORY_DAYS)
    panel, spy, failed = load_panel(wanted, str(start.date()), str(last), workers)
    check_data(panel, spy, failed, len(wanted), last)
    trades, equity = replay(state, books, cfg, panel, spy)
    rows, learned = [], []
    first = state["decisions"] == 0                 # the very first run does not wait for Tuesday
    if state["last_decision_week"] != week_of(last) and (first or last >= decision_session(last)):
        memory = dynamic.Memory.load(ROOT / "memory.npz", state_dir / "memory.csv")
        rows, learned = decide(state, books, cfg, panel, spy, now, last, names, memory)
    state["books"] = [b.to_dict() for b in books]
    append_csv(state_dir / "trades.csv", trades)
    append_csv(state_dir / "equity.csv", equity)
    append_csv(state_dir / "decisions.csv", rows)
    append_csv(state_dir / "memory.csv", learned)
    path.write_text(json.dumps(state, separators=(",", ":")))
    (state_dir / "REPORT.md").write_text(report.render(state, cfg, state_dir, names))
    return state


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=ROOT / "state")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text())
    universe = pd.read_csv(ROOT / "universe.csv", keep_default_na=False)
    a.state.mkdir(parents=True, exist_ok=True)
    state = run(datetime.now(timezone.utc), a.state, cfg, universe, a.workers)
    print((a.state / "REPORT.md").read_text())
    return 0 if state else 1


if __name__ == "__main__":
    sys.exit(main())
