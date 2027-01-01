"""The simulation of the three winners bots for the page, 7.2019 to 12.2026, like the other bots: before tax, in state/league/past.json.

    python research/winners_past.py PRICES     PRICES: dead_ohlcv.parquet, daily prices of companies that no longer trade
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import last_year_winners_tax as W
from bot import metrics as M
from bot import winners
from bot.prices import fetch

P = {k: (b["open"] * b["factor"], b["close"] * b["factor"]) for k, b in W.B.items() if b is not None}
dead = pd.read_parquet(sys.argv[1])
for k, y in (("MRO", 2022), ("HES", 2023)):                        # bought by other companies since; quoted prices, plus the dividends of the year
    f = dead[(dead["sym"] == k) & (pd.to_datetime(dead["date"]).dt.year == y)].set_index("date")[["o", "c"]].astype(float); f.columns = ["open", "close"]
    paid = {"MRO": 0.32, "HES": 1.75}[k] * np.linspace(0, 1, len(f))
    P[k] = f["open"], f["close"] + paid
spy = P["SPY"]; t = spy[1].loc["2019-07-01":"2026-12-28"].index
path = Path(__file__).resolve().parents[1] / "state/league/past.json"; past = json.loads(path.read_text())
bills = fetch("^IRX", "2019-06-25", "2026-12-29")["close"].reindex(t, method="ffill").ffill().bfill()
line = spy[1].loc[t] / spy[0][t[0]] * 5e4
lg = lambda s: np.log(s).diff().fillna(np.log(s.iloc[0] / 5e4)); S = lg(line); year = lambda r: round(float(100 * (np.exp(r.sum() * 252 / len(r)) - 1)), 1)
print("SPY here", year(S), "in the file", past["spy_year"][0])
for name, (n, careful) in winners.BOTS.items():
    v, out, returns = 5e4, [line[line.index.year == 2019]], []
    v = out[0].iloc[-1]
    for y in range(2020, 2027):
        d = t[t.year == y]; v0 = v * spy[0][d[0]] / spy[1][spy[1].index < d[0]].iloc[-1]           # the night before the first open, in the index
        if careful and not W.above[y - 1]:
            s = v0 * spy[1][d] / spy[0][d[0]]
        else:
            part = [(v0 / n - 2.5) * 0.9995 * P[k][1].reindex(d).ffill() / P[k][0][d[0]] for k in W.TOP5[y - 1][:n]]
            returns += [100 * (x.iloc[-1] * 0.9995 / (v0 / n) - 1) for x in part]; s = sum(part); s.iloc[-1] = s.iloc[-1] * 0.9995 - 2.5 * n
        out.append(s); v = s.iloc[-1]
    e = pd.concat(out); L = lg(e); g = (L - S).groupby(np.arange(len(L)) // 5).sum()
    past["bots"][name] = {"year": [year(L), year(L[:"2022"]), year(L["2023":])], "fall": round(float(100 * (e / e.cummax() - 1).min())), "t": round(float(g.mean() / g.std() * len(g) ** 0.5), 2), "trades": len(returns), "mean": round(float(np.mean(returns)), 2),
                          "curve": [round(float(100 * (x / 5e4 - 1)), 1) for x in e.groupby(e.index.to_period("M")).last()]} | {q: x for q, x in M.measures(e, line, 5e4, bills).items() if q != "days"} | M.trades(returns)
    print(name, {k: x for k, x in past["bots"][name].items() if k != "curve"}, len(past["bots"][name]["curve"]), len(past["months"]))
path.write_text(json.dumps(past, separators=(",", ":")))
