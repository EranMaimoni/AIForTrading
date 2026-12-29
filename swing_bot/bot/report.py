"""Hebrew status report of the paper account (state/REPORT.md)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REASONS = {"stop": "סטופ", "target": "טייק-פרופיט", "time": "תום הזמן", "rank": "הציון ירד", "delisted": "הפסיקה להיסחר"}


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


def performance(state: dict, cfg: dict, equity: pd.DataFrame, trades: pd.DataFrame, name: str) -> dict:
    """Everything the go-live conditions need about one strategy."""
    cap, n = cfg["capital"], int((trades["book"] == name).sum()) if not trades.empty else 0
    if equity.empty:
        return {"return": 0.0, "spy": 0.0, "percentile": 0.0, "drawdown": 0.0, "trades": n, "started": False}
    last = equity.iloc[-1]
    return {"return": 100 * (float(last[name]) / cap - 1), "spy": 100 * (float(last["SPY"]) / cap - 1), "percentile": float(last[f"{name}_beats_random_pct"]),
            "drawdown": max_drawdown(equity[name], cap), "trades": n, "started": True}


def gate(state: dict, cfg: dict, equity: pd.DataFrame, trades: pd.DataFrame, name: str) -> list[tuple[str, str, bool]]:
    """The go-live conditions of one strategy, fixed in config.json before the first trade."""
    g, p, decisions = cfg["gate"], performance(state, cfg, equity, trades, name), state["decisions"]
    on_time = 100 * (1 - state["late_decisions"] / decisions) if decisions else 100.0
    return [
        (f"לפחות {g['min_decisions']} החלטות שבועיות", str(decisions), decisions >= g["min_decisions"]),
        (f"לפחות {g['min_trades']} עסקאות סגורות", str(p["trades"]), p["trades"] >= g["min_trades"]),
        ("תשואה גבוהה מ-SPY באותה תקופה", f"{_pct(p['return'])} מול {_pct(p['spy'])}", p["started"] and p["return"] > p["spy"]),
        (f"עדיף על {g['min_control_percentile']}% מהבוטים האקראיים", f"{p['percentile']:.0f}%", p["started"] and p["percentile"] >= g["min_control_percentile"]),
        (f"ירידה מקסימלית קטנה מ-{g['max_drawdown_pct']}%", _pct(p["drawdown"]), p["started"] and p["drawdown"] > -g["max_drawdown_pct"]),
        (f"לפחות {g['min_on_time_pct']}% מההחלטות נרשמו בזמן", f"{on_time:.0f}%", on_time >= g["min_on_time_pct"]),
    ]


SIGNAL_NAMES = {   # what a positive and a negative weight mean
    "mom": ("עלו חזק בשנה האחרונה", "עלו מעט בשנה האחרונה"),
    "resmom": ("עלו השנה יותר מהשוק", "עלו השנה פחות מהשוק"),
    "high52": ("קרובות לשיא השנתי", "רחוקות מהשיא השנתי"),
    "rev5": ("ירדו השבוע", "עלו השבוע"),
    "rev21": ("ירדו החודש", "עלו החודש"),
    "calm": ("רגועות", "תנודתיות"),
    "nolottery": ("בלי קפיצות יומיות גדולות", "עם קפיצות יומיות גדולות"),
    "news": ("עלו ביום החדשות הגדול", "ירדו ביום החדשות הגדול"),
    "attention": ("עם מחזור מסחר חריג", "עם מחזור מסחר נמוך מהרגיל"),
    "lowbeta": ("פחות רגישות לשוק", "יותר רגישות לשוק"),
    "strong_buy": ("ברשימת Strong Buy", "מחוץ לרשימת Strong Buy"),
    "day_mom": ("עלו השנה בשעות המסחר", "ירדו השנה בשעות המסחר"),
    "day_rev": ("ירדו החודש בשעות המסחר", "עלו החודש בשעות המסחר"),
}


def learned_text(info: dict | None) -> list[str]:
    if not info:
        return []
    order = sorted(info["weights"].items(), key=lambda kv: -abs(kv[1]))[:4]
    likes = ", ".join(SIGNAL_NAMES[k][v < 0] for k, v in order if v)
    years = ", ".join(str(y) for y in info["years"])
    s = info["state"]
    return ["## מה הבוט הדינמי למד השבוע", "",
            f"SPY נמצא {abs(100 * s['trend']):.1f}% {'מעל ' if s['trend'] > 0 else 'מתחת ל'}ממוצע 200 הימים. "
            f"מתוך 30 שנה, {info['weeks']} השבועות הכי דומים להיום הם בעיקר מהשנים {years}.", "",
            f"לפי מה שעבד בשבועות האלה, הוא מעדיף עכשיו מניות: **{likes}**.", ""]


def account(name: str, state: dict, cfg: dict, trades: pd.DataFrame, names: dict) -> list[str]:
    """Orders, open positions and closed trades of one strategy."""
    book = next(b for b in state["books"] if b["name"] == name)
    rules, label = book["rules"], cfg["books"][name]["label"]
    out = [f"# התיק ה{label}", ""]
    if book["orders"]:
        size = book["equity"] / rules["slots"]
        rows = [[f"**{o['symbol']}**", names.get(o["symbol"], ""), f"{o['ref_price']:.2f}", f"{size / o['ref_price']:.2f}",
                 _level(o["ref_price"], -rules["stop_atr"] * o["atr"]), _level(o["ref_price"], rules["target_atr"] * o["atr"])] for o in book["orders"]]
        out += [f"### לקנות בפתיחה של {book['orders'][0]['session']}", "",
                _table(["מניה", "חברה", "מחיר אחרון", "כמות", "סטופ", "טייק-פרופיט"], rows), "",
                "הסטופ והטייק מחושבים סופית ממחיר הקנייה בפועל.", ""]
    exits = [p for p in book["positions"] if p["exit_reason"]]
    if exits:
        out += ["### למכור בפתיחה הבאה", "", ", ".join(f"**{p['symbol']}** ({REASONS.get(p['exit_reason'], p['exit_reason'])})" for p in exits), ""]
    if book["positions"]:
        rows = [[f"**{p['symbol']}**", p["entry_session"], f"{p['entry_price']:.2f}", f"{p['last_close']:.2f}",
                 _pct(100 * (p["last_close"] / p["entry_price"] - 1)), f"{p['stop']:.2f}" if p["stop"] else "-",
                 f"{p['target']:.2f}" if p["target"] else "-", p["sessions_held"]]
                for p in sorted(book["positions"], key=lambda p: -p["last_close"] / p["entry_price"])]
        out += [f"### פוזיציות פתוחות ({len(rows)} מתוך {rules['slots']})", "",
                _table(["מניה", "נקנתה", "מחיר קנייה", "עכשיו", "שינוי", "סטופ", "טייק", "ימי מסחר"], rows), ""]
    own = trades[trades["book"] == name] if not trades.empty else trades
    s = summary(own)
    if s["n"]:
        out += ["### עסקאות סגורות", "",
                f"{s['n']} עסקאות, {s['win']:.0f}% ברווח, ממוצע {_pct(s['avg'], 2)} לעסקה "
                f"(רווח ממוצע {_pct(s['avg_win'])}, הפסד ממוצע {_pct(s['avg_loss'])}).", "",
                _table(["מניה", "כניסה", "יציאה", "סיבה", "תוצאה"],
                       [[t["symbol"], t["entry"], t["exit"], REASONS.get(t["reason"], t["reason"]), _pct(float(t["return_pct"]))] for _, t in own.tail(10).iloc[::-1].iterrows()]), ""]
    return out


def render(state: dict, cfg: dict, state_dir: Path, names: dict) -> str:
    equity, trades, decisions = (_read(state_dir / f) for f in ("equity.csv", "trades.csv", "decisions.csv"))
    cap, own = cfg["capital"], list(cfg["books"])
    out = ["# בוט הסווינג - חשבון נייר", "", f"נתונים עד סוף המסחר של **{state['last_session']}**. גרסה {cfg['version']}. כסף אמיתי: אין.", ""]

    if equity.empty:
        out += ["הבוט הרגע התחיל. הפקודות הראשונות למטה עוד לא בוצעו.", ""]
    else:
        last = equity.iloc[-1]
        lines = [(f"**{cfg['books'][b]['label']}**", b, f"{float(last[f'{b}_beats_random_pct']):.0f}%") for b in own]
        lines += [("SPY, קנה והחזק", "SPY", ""), (f"SPY, רק מעל ממוצע {cfg['trend_sessions']} יום", "SPY_trend", ""), ("בוט אקראי חציוני", "random_p50", "")]
        rows = [[label, _pct(100 * (float(last[k]) / cap - 1)), _pct(max_drawdown(equity[k], cap)), better] for label, k, better in lines]
        out += [_table(["", f"תשואה מאז {equity.iloc[0]['date']}", "ירידה מקסימלית", "עדיף על אקראיים"], rows), "",
                f"האקראיים הם {cfg['groups']['random']['count']} בוטים שבוחרים מניות בהגרלה, עם אותם סטופ, טייק ועלויות.", ""]

    checks = {b: gate(state, cfg, equity, trades, b) for b in own}
    passed = [cfg["books"][b]["label"] for b in own if all(ok for *_, ok in checks[b])]
    out += ["## האם מותר לעבור לכסף אמיתי?", "",
            "**" + (f"כל התנאים התקיימו: {', '.join(passed)}." if passed else "עדיין לא.") + "** התנאים נקבעו מראש ולא משתנים תוך כדי.", "",
            _table(["תנאי", *(cfg["books"][b]["label"] for b in own)],
                   [[checks[own[0]][k][0], *(f"{checks[b][k][1]} {'✅' if checks[b][k][2] else '⬜'}" for b in own)] for k in range(len(checks[own[0]]))]), ""]
    out += learned_text(state["learned"])
    out += ["## על מה מבוסס התיק השני", "",
            "תשעה נתונים במשקל שווה: דירוג Zacks, שינויים בתחזיות הרווח וההכנסות, הדוח האחרון והתגובה אליו, דוח קרוב, ומחיר האופציות. "
            "מניה נמכרת כשהיא יוצאת מ-200 הציונים הגבוהים, או בסטופ או בטייק-פרופיט.", ""]
    for b in own:
        out += account(b, state, cfg, trades, names)
    if not decisions.empty:
        d = decisions.iloc[-1]
        out += [f"בסריקה האחרונה ({d['data_session']}) נבדקו {d['stocks_scanned']} מניות, {d['liquid']} מהן נזילות מספיק.", ""]
    if state["weeks_without_list"]:
        out += [f"שבועות שבהם המידע על החברות לא היה זמין והתיק מבוסס המידע לא קנה: {state['weeks_without_list']}.", ""]
    return "\n".join(out)
