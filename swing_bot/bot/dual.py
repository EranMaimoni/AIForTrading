"""Paper book "dual": Israeli shares that trade in Tel Aviv and in New York (protocol 18).

    python -m bot.dual orders     after the New York close and before the Tel Aviv open: write limit prices, append-only
    python -m bot.dual report     what happened to the orders

The parity price is the New York close times the dollar rate. A buy order is limited to 0.5% below it, for the opening
auction in Tel Aviv, and what was bought is sold in the closing auction of the same day. The money is divided equally
between all the eligible shares, so no credit is needed. Nothing is ever sent to a broker.
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .prices import fetch
from .run import append_csv, last_complete_session

STATE = Path(__file__).resolve().parents[1] / "state" / "dual"
SYMBOLS = "TEVA NICE ESLT TSEM NVMI CAMT ORA ICL FORTY ENLT KEN GILT AUDC ALLT KMDA TATT BWAY PERI OPK CGEN".split()
BELOW, COST, MIN_TURNOVER = 0.005, 0.0007, 5e6          # under parity; a side; shekels a day
OPENS_UTC = 6                                           # the auction is between 6:25 and 7:00 UTC, summer and winter


def parity(home: pd.DataFrame, abroad: pd.DataFrame, rate: pd.Series) -> pd.Series:
    """Price in agorot that matches the last New York close known before each Tel Aviv day."""
    def known(x: pd.Series) -> pd.Series:
        x = pd.Series(x.values, index=x.index + timedelta(days=1))
        return x.reindex(x.index.union(home.index)).ffill(limit=4).reindex(home.index)
    return known(abroad["close"]) * known(rate) * 100


def eligible(home: pd.DataFrame, par: pd.Series) -> bool:
    ratio = (home["close"] / par).tail(60).median()
    return len(home) >= 100 and 0.9 <= ratio <= 1.1 and (home["dollar_volume"] / 100).tail(250).median() >= MIN_TURNOVER


def results(orders: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per share and Tel Aviv day, judged by the newest order written before that day opened."""
    rows = []
    for symbol, mine in orders.groupby("symbol"):
        home = bars.get(symbol)
        if home is None:
            continue
        before = home["close"].shift()
        for day, bar in home.iterrows():
            opened = pd.Timestamp(day, tz="UTC") + timedelta(hours=OPENS_UTC)
            live = mine[(mine["decided_at"] < opened) & (mine["us_day"] < day) & (mine["us_day"] >= day - timedelta(days=4))]
            if live.empty:
                continue
            o = live.iloc[-1]
            stale = bar["open"] == before.get(day)      # an old price, not one that could be bought
            filled = bool(bar["open"] <= o["limit"] and not stale and bar["open"] > 0.85 * o["parity"])
            rows.append({"day": day, "symbol": symbol, "limit": o["limit"], "open": bar["open"], "close": bar["close"], "filled": filled, "gross": bar["close"] / bar["open"] - 1 if filled else 0.0, "share": 1 / o["eligible"]})
    return pd.DataFrame(rows)


def write_orders(state: Path, now: datetime) -> list[dict]:
    last = last_complete_session(now)
    start = str(now.date() - timedelta(days=420))
    get = lambda s: fetch(s, start, str(now.date()))
    with ThreadPoolExecutor(6) as pool:
        rate, *all_bars = pool.map(get, ["ILS=X"] + [x for s in SYMBOLS for x in (f"{s}.TA", s)])
    rate, rows = rate["close"], []
    for k, s in enumerate(SYMBOLS):
        home, abroad = all_bars[2 * k], all_bars[2 * k + 1]
        if home is None or abroad is None:
            continue
        abroad = abroad[abroad.index <= str(last)]
        if str(abroad.index[-1].date()) != str(last) or not eligible(home, parity(home, abroad, rate)):
            continue
        p = float(abroad["close"].iloc[-1] * rate.iloc[-1] * 100)
        rows.append({"decided_at": now.isoformat(timespec="seconds"), "us_day": str(last), "symbol": s, "parity": round(p, 1), "limit": round(p * (1 - BELOW), 1)})
    done = {(r["us_day"], r["symbol"]) for r in csv.DictReader((state / "orders.csv").open())} if (state / "orders.csv").exists() else set()
    new = [r | {"eligible": len(rows)} for r in rows if (r["us_day"], r["symbol"]) not in done]
    state.mkdir(parents=True, exist_ok=True)
    append_csv(state / "orders.csv", new)
    return new


def render(r: pd.DataFrame) -> str:
    pct = lambda x: f"\u200e{100 * x:+.2f}%"
    L = ["# תיק הדואליות - נייר בלבד", "", "קונים במכרז הפתיחה בתל אביב מניה שנפתחת 0.5% ויותר מתחת למחיר בניו יורק, ומוכרים בסגירה באותו יום.", ""]
    if r.empty:
        return "\n".join(L + ["עדיין אין תוצאות.", ""])
    f = r[r["filled"]]
    daily = (f["share"] * (f["gross"] - 2 * COST)).groupby(f["day"]).sum().reindex(sorted(r["day"].unique())).fillna(0)
    error = f["gross"].std() / len(f) ** 0.5 if len(f) > 1 else float("nan")
    L += ["| | |", "|---|---|", f"| ימי מסחר | {len(daily)} |", f"| עסקאות | {len(f)} |", f"| תשואת התיק אחרי עמלות | {pct((1 + daily).prod() - 1)} |"]
    if len(f):
        L += [f"| רווח ממוצע לעסקה לפני עמלות | {pct(f['gross'].mean())} (טווח טעות {pct(2 * error)}) |"]
    L += [f"| צריך כדי לכסות עמלות | {pct(2 * COST)} |", "", "**הכרעה אחרי 200 עסקאות:** רווח ממוצע שגבוה מהעמלות ביותר משתי טעויות תקן. ואז רק אם מחיר הפתיחה אומת מול הבורסה.", ""]
    if len(f):
        L += ["## עסקאות אחרונות", "", "| יום | מניה | הוראה עד | פתיחה | סגירה | תוצאה |", "|---|---|---|---|---|---|"]
        L += [f"| {x.day.date()} | {x.symbol} | {x.limit:,.0f} | {x.open:,.0f} | {x.close:,.0f} | {pct(x.gross)} |" for x in f.sort_values("day", ascending=False).head(30).itertuples()] + ["", "המחירים באגורות.", ""]
    return "\n".join(L)


def main(argv=None, state: Path = STATE, now: datetime | None = None) -> int:
    command, now = (argv or sys.argv[1:] or ["report"])[0], now or datetime.now(timezone.utc)
    if command == "orders":
        print("orders written:", len(write_orders(state, now)))
    path = state / "orders.csv"
    if not path.exists():
        print("no orders yet")
        return 0
    o = pd.read_csv(path, parse_dates=["us_day"])
    o["decided_at"] = pd.to_datetime(o["decided_at"], utc=True)
    names, start = sorted(o["symbol"].unique()), str((o["us_day"].min() - timedelta(days=7)).date())
    end = now.date() if now.hour >= 16 else now.date() - timedelta(days=1)             # Tel Aviv has closed
    with ThreadPoolExecutor(6) as pool:
        bars = dict(zip(names, pool.map(lambda s: fetch(f"{s}.TA", start, str(end)), names)))
    r = results(o, bars)
    (state / "REPORT.md").write_text(render(r))
    print("days", r["day"].nunique() if len(r) else 0, "| trades", int(r["filled"].sum()) if len(r) else 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
