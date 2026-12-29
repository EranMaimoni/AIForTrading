"""Decision calendar and point-in-time Strong Buy membership, shared by all final tests."""

import sys, numpy as np, pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot.us_calendar import decision_session


def decision_mask(dates):
    """last session of the week up to Tuesday (same rule as the bot), snapped to sessions that really took place"""
    have = set(dates)
    out = np.zeros(len(dates), bool)
    seen = set()
    for t, d in enumerate(dates):
        w = d.isocalendar()[:2]
        if w in seen:
            continue
        x = pd.Timestamp(decision_session(d.date()))
        if x in have:
            out[dates.get_loc(x)] = True
            seen.add(w)
        elif d > x:
            out[t] = True
            seen.add(w)
    return out


def strong_buy(P, dec, path="../data/rank1.parquet", maxage=9):
    """SB[t,i] at each decision close: newest snapshot dated before the decision day, not older than maxage days"""
    r = pd.read_parquet(path)
    r["date"] = pd.to_datetime(r.date)
    syms = P["syms"]
    si = {s: k for k, s in enumerate(syms)}
    rn = pd.read_csv("../data/renames.csv", keep_default_na=False)
    rn = dict(zip(rn.iloc[:, 0], rn.iloc[:, 1]))
    V = P["valid"]
    dates = P["dates"]
    n = r.groupby("date").size()
    snaps = n[n >= 50].index
    SB = np.zeros(V.shape, bool)
    G = {d: h.act_symbol.values for d, h in r.groupby("date")}
    miss = 0
    tot = 0
    used = {}
    for t in np.flatnonzero(dec):
        k = snaps.searchsorted(dates[t]) - 1
        if k < 0 or (dates[t] - snaps[k]).days > maxage:
            continue
        used[t] = snaps[k]
        for s in G[snaps[k]]:
            tot += 1
            c = [si[x] for x in (s, rn.get(s), s + ".old") if x in si]
            c = [i for i in c if V[t, i]]
            if c:
                SB[t, c[-1] if s + ".old" in si and V[t, si.get(s + ".old", 0)] else c[0]] = True
            else:
                miss += 1
    return SB, used, (tot, miss)


if __name__ == "__main__":
    d = pd.read_pickle("../data/index.pkl")["SPY"].index
    d = d[(d >= "2017-10-01") & (d <= "2026-12-28")]
    m = decision_mask(d)
    x = d[m]
    print(len(x), x.day_name().value_counts().to_dict(), pd.Series(x).diff().dt.days.value_counts().to_dict())
