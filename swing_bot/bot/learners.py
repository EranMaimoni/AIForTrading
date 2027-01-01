"""Four bots that hold what the other bots of the three winners hold (protocol 42). Three choose among them every January by the last
three years; the fourth holds all ten alike and learns nothing, as the yardstick.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import winners

# the ten bots, and the combination that each of them is: stock, market, dates, size, beside (protocol 40)
POOL = {"top3": ("hold", "none", 1, "equal", "none"), "top3_200": ("hold", "year", 1, "equal", "none"), "top3_own": ("own", "none", 1, "equal", "none"), "top3_half": ("own", "none", 1, "equal", "index"),
        "top3_gold": ("own", "none", 1, "equal", "gold"), "top3_target": ("own", "none", 1, "target", "none"), "top3_bear": ("own", "month", 1, "equal", "none"), "top3_four": ("own", "none", 4, "equal", "none"),
        "top3_four_200": ("own", "year", 4, "equal", "none"), "top3_calm": ("own", "year", 4, "target", "none")}
RULES = {"learn_best": "best", "learn_three": "three", "learn_parts": "parts", "learn_none": "all"}
PLACES = {"learn_best": 12, "learn_three": 14, "learn_parts": 14, "learn_none": 14}
WORDS = {"own": "יוצא וחוזר לפי ממוצע 200", "hold": "מחזיק כל השנה", "year": "בלי רשימה שמתחילה בשוק חלש", "month": 'אג"ח בכל חודש שהשוק חלש', 1: "תאריך אחד", 4: "4 תאריכים", "target": "גודל לפי תנודתיות", "index": "חצי בסנופי", "gold": 'רבע זהב ורבע אג"ח'}
YEARS = 3


def choose(rule: str, score: dict[str, float]) -> dict:
    """{method: share of the money}. A method is a bot, "index", or a combination (stock, market, dates, size, beside). `score` holds the ten bots and "index"."""
    if rule == "all":
        return {k: 1 / len(POOL) for k in POOL}
    if rule == "parts":
        gain = lambda a, b: score[a] - score[b]
        top = lambda **v: max(v, key=v.get)
        return {("own" if gain("top3_own", "top3") > 0 else "hold",
                 top(none=0.0, year=gain("top3_four_200", "top3_four"), month=gain("top3_bear", "top3_own")),
                 4 if gain("top3_four", "top3_own") > 0 else 1,
                 "target" if gain("top3_target", "top3_own") + gain("top3_calm", "top3_four_200") > 0 else "equal",
                 top(none=0.0, index=gain("top3_half", "top3_own"), gold=gain("top3_gold", "top3_own"))): 1.0}
    order = sorted(score, key=score.get, reverse=rule != "worst")
    n = 3 if rule == "three" else 1
    return {k: 1 / n for k in order[:n]}


def scores(folder: Path, rows: list[dict], year: int) -> dict[str, float] | None:
    """Growth a month of the ten bots and the index over the three years before `year`: the league itself from 2027, and before it the simulation in learning.json."""
    if not (folder / "learning.json").exists():
        return None
    past = pd.DataFrame(json.loads((folder / "learning.json").read_text()))
    e = pd.concat([pd.read_csv(folder / "equity.csv") if (folder / "equity.csv").exists() else pd.DataFrame(), pd.DataFrame(rows)])
    if len(e):
        worth = e.assign(month=e["date"].astype(str).str[:7]).drop_duplicates("date", keep="last").groupby("month").last().rename(columns={"SPY": "index"})
        live = np.log(worth.reindex(columns=past.columns).astype(float)).diff()
        past = pd.concat([past, live[live.index > past.index[-1]]])
    window = past.loc[f"{year - YEARS}-01":f"{year - 1}-12"]
    return None if len(window) < 12 * YEARS or window.isna().any().any() else window.mean().to_dict()


def key(entry: date) -> str | None:
    """Changes with the month, or when a list was written late."""
    lists = [q for q in winners.quarters(entry) if winners.three(q)]
    return f"{entry:%Y-%m}:" + ",".join(lists) if lists else None


def combination(method, entry: date, x, markets: dict[str, bool]) -> dict[str, float]:
    """{symbol: share} of one combination; what is missing from 1 is in the index. Shares of stocks without a price tonight are kept in, so that they are not sold."""
    stock, market, dates, size, beside = method
    part = 1.0 if beside == "none" else 0.5
    out = {"IEF": 0.25, "GLD": 0.25} if beside == "gold" else {}
    if market == "month" and not x["above200"]["SPY"]:
        return out | {"IEF": out.get("IEF", 0) + part}
    for quarter in winners.quarters(entry) if dates == 4 else [f"{entry.year - 1}-12"]:
        if market == "year" and not markets.get(quarter, False):
            continue
        for q in winners.three(quarter) or ():
            known, w = q in x.index and x["atr"][q] > 0, part / 3 / dates
            if stock == "own" and known and not x["above200"][q]:
                continue
            if size == "target" and known:
                w *= min(1.0, winners.TARGET / max(0.05, -float(x["calm"][q]) * 252 ** 0.5))
            out[q] = out.get(q, 0) + w
    return out


def plan(chosen: list, entry: date, x, markets: dict[str, bool]) -> tuple[dict[str, float], set[str]]:
    """`chosen`: [[method, share], ...] of the year. Like winners.plan."""
    out = {}
    for method, share in chosen:
        for q, w in ({} if method == "index" else combination(POOL[method] if isinstance(method, str) else method, entry, x, markets)).items():
            out[q] = out.get(q, 0) + share * w
    unknown = {q for q in out if q not in x.index or not x["atr"][q] > 0}
    return {q: w for q, w in out.items() if q not in unknown}, unknown


def words(chosen: list, label) -> str:
    """What the bot holds this year, in Hebrew. `label`: the name of a bot."""
    return "; ".join("S&P 500" if m == "index" else label(m) if isinstance(m, str) else " + ".join(WORDS[v] for v in m if v in WORDS) for m, _ in chosen)
