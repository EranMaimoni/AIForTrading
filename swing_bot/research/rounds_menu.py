"""Contestant R of PROTOCOL.md: a menu of familiar swing rules with stop and target.
Each round picks the rule with the best Sharpe ratio in the three build years and trades it in the next year.
  python rounds_menu.py run        simulate every rule in every year (prints nothing about results)
  python rounds_menu.py show 1 2   results of the given stages only
"""
import sys, time
import numpy as np
import pandas as pd
from rounds import Bot, Data, NAMES, STAGES, top

X = {n: k for k, n in enumerate(NAMES)}
SIGNAL = {
    "momentum": lambda D: np.where(D.up, D.X[:, X["mom"]], -9),
    "steady momentum": lambda D: np.where(D.up, D.X[:, X["resmom"]], -9),
    "near the 52-week high": lambda D: D.X[:, X["high52"]],
    "dip in a strong stock": lambda D: np.where(D.up & (D.X[:, X["mom"]] > 0.2), D.X[:, X["rev5"]], -9),
    "calm uptrend": lambda D: np.where(D.up, D.X[:, X["calm"]], -9),
    "news drift": lambda D: np.where(D.up, D.X[:, X["news"]], -9),
    "monthly losers": lambda D: D.X[:, X["rev21"]],
}
EXIT = {
    "stop 5 target 10": dict(sm=5.0, tm=10.0, tr=5.0, maxd=60),
    "stop 3 target 6": dict(sm=3.0, tm=6.0, tr=3.0, maxd=60),
    "stop 2 target 4": dict(sm=2.0, tm=4.0, tr=0.0, maxd=20),
    "trailing stop 8": dict(sm=8.0, tm=0.0, tr=8.0, maxd=120),
    "time only": dict(sm=0.0, tm=0.0, tr=0.0, maxd=60),
}


def run(D):
    bot, out = Bot(D), {}
    for name, f in SIGNAL.items():
        p = f(D).astype(np.float32)
        for e, k in EXIT.items():
            for Y in range(1996, 2027):
                out[f"{name}|{e}|{Y}"] = bot.run(lambda w: top(D, p, w), f"{Y}-01-01", f"{Y}-12-31", n=60, **k).mean(0)
    for Y in range(1996, 2027):
        out[f"random|stop 5 target 10|{Y}"] = bot.run(lambda w: np.arange(D.start[w], D.start[w + 1]), f"{Y}-01-01", f"{Y}-12-31", n=300).mean(0)
    np.savez("../data/rounds_menu.npz", **out)


def show(stages):
    z = np.load("../data/rounds_menu.npz")
    rules = [(a, b) for a in SIGNAL for b in EXIT]
    daily = lambda a, b, Y: np.diff(np.r_[1e4, z[f"{a}|{b}|{Y}"]]) / np.r_[1e4, z[f"{a}|{b}|{Y}"]][:-1]
    year = lambda a, b, Y: 100 * (z[f"{a}|{b}|{Y}"][-1] / 1e4 - 1)
    rows = []
    for s in stages:
        for Y in range(STAGES[s][0], STAGES[s][1] + 1):
            build = {r: np.concatenate([daily(*r, y) for y in range(Y - 3, Y)]) for r in rules}
            best = max(rules, key=lambda r: build[r].mean() / build[r].std())
            ref = [year("random", "stop 5 target 10", y) for y in range(Y - 3, Y)]
            rows.append(dict(stage=s, year=Y, rule=" / ".join(best), build_vs_random=np.mean([year(*best, y) for y in range(Y - 3, Y)]) - np.mean(ref),
                             test=year(*best, Y), random=year("random", "stop 5 target 10", Y), menu_mean=np.mean([year(*r, Y) for r in rules])))
    t = pd.DataFrame(rows)
    t["test_vs_random"] = t.test - t.random
    print(t.round(1).to_string(index=False))
    g = t.groupby("stage")[["build_vs_random", "test_vs_random"]].mean()
    print(g.round(1).to_string())
    x = t.test_vs_random
    print(f"all shown: build {t.build_vs_random.mean():+.1f}%/yr vs random, test {x.mean():+.1f}%/yr (t {x.mean() / x.std() * len(x) ** 0.5:.1f}), better than random in {int((x > 0).sum())} of {len(x)} years")
    return t


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "run":
        run(Data())
    else:
        show([int(x) for x in sys.argv[2:]])
    print("secs", round(time.time() - t0))
