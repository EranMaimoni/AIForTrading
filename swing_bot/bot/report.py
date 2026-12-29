"""Hebrew status report of the paper account (state/REPORT.md)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REASONS = {"stop": "סטופ", "target": "טייק-פרופיט", "time": "תום הזמן", "delisted": "הפסיקה להיסחר"}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame()


def _table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _pct(x: float, digits: int = 1) -> str:
    return f"{x:+.{digits}f}%"


def _level(price: float, distance: float) -> str:
    return f"{price + distance:.2f} ({_pct(100 * distance / price, 0)})" if distance else "-"


def max_drawdown(equity: pd.Series, start: float) -> float:
    e = np.r_[start, equity.to_numpy(dtype=float)]
    return 100 * float((e / np.maximum.accumulate(e) - 1).min())


def summary(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"n": 0}
    r = trades["return_pct"].astype(float)
    gains, losses = r[r > 0].sum(), -r[r <= 0].sum()
    return {"n": len(r), "win": 100 * (r > 0).mean(), "avg": r.mean(),
            "avg_win": r[r > 0].mean() if (r > 0).any() else 0.0, "avg_loss": r[r <= 0].mean() if (r <= 0).any() else 0.0,
            "profit_factor": gains / losses if losses else float("inf")}


def gate(state: dict, cfg: dict, equity: pd.DataFrame, trades: pd.DataFrame) -> list[tuple[str, str, bool]]:
    """The go-live conditions, fixed in config.json before the first trade."""
    g, cap = cfg["gate"], cfg["capital"]
    if equity.empty:
        main = spy = pct = dd = 0.0
    else:
        last = equity.iloc[-1]
        main, spy = 100 * (float(last["main"]) / cap - 1), 100 * (float(last["SPY"]) / cap - 1)
        pct, dd = float(last["main_beats_random_pct"]), max_drawdown(equity["main"], cap)
    n = int((trades["book"] == "main").sum()) if not trades.empty else 0
    decisions = state["decisions"]
    on_time = 100 * (1 - state["late_decisions"] / decisions) if decisions else 100.0
    return [
        (f"לפחות {g['min_decisions']} החלטות שבועיות", str(decisions), decisions >= g["min_decisions"]),
        (f"לפחות {g['min_trades']} עסקאות סגורות", str(n), n >= g["min_trades"]),
        ("תשואה גבוהה מ-SPY באותה תקופה", f"{_pct(main)} מול {_pct(spy)}", bool(len(equity)) and main > spy),
        (f"עדיף על {g['min_control_percentile']}% מהבוטים האקראיים לפחות", f"{pct:.0f}%", bool(len(equity)) and pct >= g["min_control_percentile"]),
        (f"ירידה מקסימלית קטנה מ-{g['max_drawdown_pct']}%", _pct(dd), bool(len(equity)) and dd > -g["max_drawdown_pct"]),
        (f"לפחות {g['min_on_time_pct']}% מההחלטות נרשמו בזמן", f"{on_time:.0f}%", on_time >= g["min_on_time_pct"]),
    ]


def render(state: dict, cfg: dict, state_dir: Path, names: dict) -> str:
    equity, trades, decisions = (_read(state_dir / f) for f in ("equity.csv", "trades.csv", "decisions.csv"))
    book = next(b for b in state["books"] if b["name"] == "main")
    rules, cap = book["rules"], cfg["capital"]
    out = ["# בוט הסווינג - חשבון נייר", "", f"נתונים עד סוף המסחר של **{state['last_session']}**. גרסה {cfg['version']}. כסף אמיתי: אין.", ""]

    if equity.empty:
        out += ["הבוט הרגע התחיל. הפקודות הראשונות למטה עוד לא בוצעו.", ""]
    else:
        last = equity.iloc[-1]
        rows = [["הבוט", _pct(100 * (float(last["main"]) / cap - 1)), _pct(max_drawdown(equity["main"], cap))],
                ["SPY (קנה והחזק)", _pct(100 * (float(last["SPY"]) / cap - 1)), _pct(max_drawdown(equity["SPY"], cap))],
                ["בוט אקראי חציוני", _pct(100 * (float(last["random_p50"]) / cap - 1)), _pct(max_drawdown(equity["random_p50"], cap))]]
        for b in cfg["books"]:
            if b != "main":
                rows.insert(1, [f"מתחרה: {cfg['books'][b]['label']}", _pct(100 * (float(last[b]) / cap - 1)), _pct(max_drawdown(equity[b], cap))])
        rows.insert(-1, [f"ממוצע {cfg['groups']['signal']['count']} תיקים מאותה רשימה", _pct(100 * (float(last["signal_mean"]) / cap - 1)), _pct(max_drawdown(equity["signal_mean"], cap))])
        out += [_table(["", f"תשואה מאז {equity.iloc[0]['date']}", "ירידה מקסימלית"], rows), "",
                f"הבוט עדיף כרגע על **{float(last['main_beats_random_pct']):.0f}%** מ-{cfg['groups']['random']['count']} בוטים שבוחרים מניות באקראי עם אותם כללי יציאה.", ""]

    checks = gate(state, cfg, equity, trades)
    passed = all(ok for *_, ok in checks)
    out += ["## האם מותר לעבור לכסף אמיתי?", "", "**" + ("כל התנאים התקיימו." if passed else "עדיין לא.") + "** התנאים נקבעו מראש ולא משתנים תוך כדי.", "",
            _table(["תנאי", "מצב", ""], [[a, b, "✅" if ok else "⬜"] for a, b, ok in checks]), ""]

    if book["orders"]:
        size = book["equity"] / rules["slots"]
        rows = [[f"**{o['symbol']}**", names.get(o["symbol"], ""), f"{o['ref_price']:.2f}", f"{size / o['ref_price']:.2f}",
                 _level(o["ref_price"], -rules["stop_atr"] * o["atr"]), _level(o["ref_price"], rules["target_atr"] * o["atr"])] for o in book["orders"]]
        out += [f"## פקודות קנייה לפתיחה של {book['orders'][0]['session']}", "",
                _table(["מניה", "חברה", "מחיר אחרון", "כמות", "סטופ", "טייק-פרופיט"], rows), "",
                "הסטופ והטייק מחושבים סופית ממחיר הקנייה בפועל.", ""]
    exits = [p for p in book["positions"] if p["exit_reason"]]
    if exits:
        out += ["## למכור בפתיחה הבאה", "", ", ".join(f"**{p['symbol']}** ({REASONS.get(p['exit_reason'], p['exit_reason'])})" for p in exits), ""]
    if book["positions"]:
        rows = [[f"**{p['symbol']}**", p["entry_session"], f"{p['entry_price']:.2f}", f"{p['last_close']:.2f}",
                 _pct(100 * (p["last_close"] / p["entry_price"] - 1)), f"{p['stop']:.2f}" if p["stop"] else "-",
                 f"{p['target']:.2f}" if p["target"] else "-", p["sessions_held"]]
                for p in sorted(book["positions"], key=lambda p: -p["last_close"] / p["entry_price"])]
        out += [f"## פוזיציות פתוחות ({len(rows)} מתוך {rules['slots']})", "",
                _table(["מניה", "נקנתה", "מחיר קנייה", "עכשיו", "שינוי", "סטופ", "טייק", "ימי מסחר"], rows), ""]

    s = summary(trades[trades["book"] == "main"]) if not trades.empty else {"n": 0}
    if s["n"]:
        out += ["## עסקאות סגורות", "",
                f"{s['n']} עסקאות, {s['win']:.0f}% ברווח, ממוצע {_pct(s['avg'], 2)} לעסקה "
                f"(רווח ממוצע {_pct(s['avg_win'])}, הפסד ממוצע {_pct(s['avg_loss'])}).", ""]
        recent = trades[trades["book"] == "main"].tail(15).iloc[::-1]
        out += [_table(["מניה", "כניסה", "יציאה", "סיבה", "תוצאה"],
                       [[t["symbol"], t["entry"], t["exit"], REASONS.get(t["reason"], t["reason"]), _pct(float(t["return_pct"]))] for _, t in recent.iterrows()]), ""]
    if not decisions.empty:
        d = decisions.iloc[-1]
        out += [f"בסריקה האחרונה ({d['data_session']}) נבדקו {d['stocks_scanned']} מניות, {d['liquid']} מהן נזילות מספיק.", ""]
    if state["skipped_decisions"]:
        out += [f"שבועות בלי קניות חדשות כי רשימת הדירוג לא הייתה זמינה: {state['skipped_decisions']}.", ""]
    return "\n".join(out)
