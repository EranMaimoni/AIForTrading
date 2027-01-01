"""The simulation of the winners bots for the page, 7.2019 to 12.2026, like the other bots: before tax, in state/league/past.json.

    python research/winners_past.py PRICES LISTS PATHS     PRICES: dead_ohlcv.parquet, daily prices of companies that no longer trade
                                                  LISTS: risk_b.npz of winners_risk_data.py, for the bots with four dates
                                                  PATHS: the csv that winners_learning.py writes, for the bots that learn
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
from bot import learners, winners
from bot.prices import fetch
import winners_risk as R

def monthly(k, d, money, fee=2.5, cost=0.0005):
    """One stock of protocol 35 through the days `d`: in the index whenever the last month closed below its own average. Returns its worth and the trades."""
    o, c = P[k]; whole = LONG.get(k, c); mean = whole.rolling(200, min_periods=60).mean(); before = whole.index[whole.index < d[0]][-1]
    c, o = c.reindex(d).ffill(), o.reindex(d).ffill(); inside, want, v, out, got, bought = False, bool(whole[before] > mean[before]), money, [], [], 0.0
    for i, t_ in enumerate(d):
        night = 1.0 if i == 0 else o[t_] / c[d[i - 1]] if inside else spy[0][t_] / spy[1][d[i - 1]]; v *= night
        if want != inside:
            v = (v - fee) * (1 - cost); inside = want
            if inside: bought = v
            else: got.append(100 * (v / bought - 1))
        v *= c[t_] / o[t_] if inside else spy[1][t_] / spy[0][t_]
        if i + 1 < len(d) and d[i + 1].month != t_.month: want = bool(whole.asof(t_) > mean.asof(t_))
        out.append(v)
    if inside: out[-1] = out[-1] * (1 - cost) - fee; got.append(100 * (out[-1] / bought - 1))
    return pd.Series(out, d), got


def pockets(k, d, money, target=0.0, guard=False, fee=2.5, cost=0.0005):
    """One stock of protocol 39 and the money beside it, in the index or, with `guard`, in bonds while the index is below its average."""
    o, c = (q.reindex(d).ffill() for q in P[k]); whole = LONG.get(k, P[k][1]); mean = whole.rolling(200, min_periods=60).mean(); vol = np.log(whole).diff().rolling(63, min_periods=21).std(ddof=0) * 252 ** 0.5
    up, before = spy[1] > spy[1].rolling(200).mean(), whole.index[whole.index < d[0]][-1]
    wish = lambda x: 0.0 if guard and not up.asof(x) or not whole.asof(x) > mean.asof(x) else min(1.0, target / vol.asof(x)) if target else 1.0
    stock, rest, now, want, hide, hidden, bought, out, got = 0.0, money, 0.0, wish(before), guard and not up.asof(before), False, 0.0, [], []
    for i, x in enumerate(d):
        if i:
            y = d[i - 1]; stock *= o[x] / c[y]; rest *= (IEF[0][x] / IEF[1][y]) if hidden else spy[0][x] / spy[1][y]
        if (want > 0) != (now > 0) or abs(want - now) > 0.09:
            total = stock + rest; new = total * want; paid = cost * abs(new - stock) + fee
            if now: got.append(100 * (o[x] * (1 - cost) / bought - 1))
            if want: bought = o[x] * (1 + cost)
            stock, rest, now = new, total - new - paid, want
        if hide != hidden: rest, hidden = rest * (1 - cost), hide
        stock *= c[x] / o[x]; rest *= IEF[1][x] / IEF[0][x] if hidden else spy[1][x] / spy[0][x]
        if i + 1 < len(d) and d[i + 1].month != x.month: want, hide = wish(x), guard and not up.asof(x)
        out.append(stock + rest)
    if now: got.append(100 * (c[d[-1]] * (1 - cost) / bought - 1)); out[-1] -= stock * cost + fee
    return pd.Series(out, d), got


def four_dates(market="none", size="equal"):
    """Growth a day of a bot with four dates: the lists come from the 500 most traded stocks, each a quarter of the money, even again every January."""
    import winners_combinations as Z, winners_risk_papers as Q
    b = R.load(sys.argv[2], "2018-02-01", "2026-12-31", unfinished=5); g = Z.one(b, "own", market, size, R.Lines(b, 12).index); w = Q.Whole([b]); c = w.calendar(g)
    return Q.split(c, [s for s in range(12) if b.at[s].month % 3 == 0])


IEF = tuple(pd.Series(f[q] * f["factor"]) for f in [fetch("IEF", "2018-01-01", "2026-12-31")] for q in ("open", "close")); GLD = tuple(pd.Series(f[q] * f["factor"]) for f in [fetch("GLD", "2018-01-01", "2026-12-31")] for q in ("open", "close"))
PLAN = {"top1_own": (1, 1.0, {}), "top3_half": (3, 0.5, {}), "top3_gold": (3, 0.5, {}), "top3_target": (3, 1.0, {"target": 0.4}), "top3_bear": (3, 1.0, {"guard": True})}
P, LONG = {k: (b["open"] * b["factor"], b["close"] * b["factor"]) for k, b in W.B.items() if b is not None}, {}
dead = pd.read_parquet(sys.argv[1])
for k, y in (("MRO", 2022), ("HES", 2023)):                        # bought by other companies since; quoted prices, plus the dividends of the year
    LONG[k] = dead[dead["sym"] == k].assign(date=pd.to_datetime(dead["date"])).set_index("date")["c"].astype(float).sort_index()       # quoted prices for the average, without the small dividends
    f = dead[(dead["sym"] == k) & (pd.to_datetime(dead["date"]).dt.year == y)].set_index("date")[["o", "c"]].astype(float); f.columns = ["open", "close"]
    paid = {"MRO": 0.32, "HES": 1.75}[k] * np.linspace(0, 1, len(f))
    P[k] = f["open"], f["close"] + paid
spy = P["SPY"]; t = spy[1].loc["2019-07-01":"2026-12-28"].index
path = Path(__file__).resolve().parents[1] / "state/league/past.json"; past = json.loads(path.read_text())
bills = fetch("^IRX", "2019-06-25", "2026-12-29")["close"].reindex(t, method="ffill").ffill().bfill()
line = spy[1].loc[t] / spy[0][t[0]] * 5e4
lg = lambda s: np.log(s).diff().fillna(np.log(s.iloc[0] / 5e4)); S = lg(line); year = lambda r: round(float(100 * (np.exp(r.sum() * 252 / len(r)) - 1)), 1)
print("SPY here", year(S), "in the file", past["spy_year"][0])
for name, (n, careful) in (winners.BOTS | {k: (0, False) for k in learners.RULES}).items():
    made = name in winners.FOUR or name in learners.RULES
    if made and len(sys.argv) < 4: continue
    v, out, returns = 5e4, [line[line.index.year == 2019]], []
    v = out[0].iloc[-1]
    for y in range(2020, 2027):
        d = t[t.year == y]; v0 = v * spy[0][d[0]] / spy[1][spy[1].index < d[0]].iloc[-1]           # the night before the first open, in the index
        if made: break
        if careful and not W.above[y - 1]:
            s = v0 * spy[1][d] / spy[0][d[0]]
        elif name in PLAN:
            n, part_, how = PLAN[name]; both = [pockets(k, d, v0 * part_ / n, **how) for k in W.TOP5[y - 1][:n]]; s = sum(x for x, _ in both); returns += [g for _, q in both for g in q]
            for (o_, c_), w in {"top3_half": [(spy, 0.5)], "top3_gold": [(IEF, 0.25), (GLD, 0.25)]}.get(name, []): s = s + v0 * w * c_[d] / o_[d[0]]
        elif name in winners.MONTHLY:
            both = [monthly(k, d, v0 / n) for k in W.TOP5[y - 1][:n]]; s = sum(x for x, _ in both); returns += [g for _, q in both for g in q]
        else:
            part = [(v0 / n - 2.5) * 0.9995 * P[k][1].reindex(d).ffill() / P[k][0][d[0]] for k in W.TOP5[y - 1][:n]]
            returns += [100 * (x.iloc[-1] * 0.9995 / (v0 / n) - 1) for x in part]; s = sum(part); s.iloc[-1] = s.iloc[-1] * 0.9995 - 2.5 * n
        out.append(s); v = s.iloc[-1]
    if made:
        f = pd.read_csv(sys.argv[3], index_col=0, parse_dates=True)[name] if name in learners.RULES else four_dates(*{"top3_four_200": ("year",), "top3_calm": ("year", "target")}.get(name, ())); f = f.reindex(t); f = f.fillna((spy[1] / spy[1].shift())[t]); e = 5e4 * f.cumprod(); returns = [0.0]
    else:
        e = pd.concat(out)
    L = lg(e); g = (L - S).groupby(np.arange(len(L)) // 5).sum()
    past["bots"][name] = {"year": [year(L), year(L[:"2022"]), year(L["2023":])], "fall": round(float(100 * (e / e.cummax() - 1).min())), "t": round(float(g.mean() / g.std() * len(g) ** 0.5), 2), "trades": 0 if made else len(returns), "mean": round(float(np.mean(returns)), 2),
                          "curve": [round(float(100 * (x / 5e4 - 1)), 1) for x in e.groupby(e.index.to_period("M")).last()]} | {q: x for q, x in M.measures(e, line, 5e4, bills).items() if q != "days"} | M.trades(returns)
    print(name, {k: x for k, x in past["bots"][name].items() if k != "curve"}, len(past["bots"][name]["curve"]), len(past["months"]))
path.write_text(json.dumps(past, separators=(",", ":")))
