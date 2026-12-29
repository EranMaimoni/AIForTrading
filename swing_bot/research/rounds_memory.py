"""Writes the past weeks that the live dynamic strategy starts from (swing_bot/memory.npz): sums only, no prices.
  python rounds_memory.py <output file>"""
import sys
import numpy as np
import pandas as pd
import rounds_dynamic as rd
from rounds import Data

sys.path.insert(0, "..")
from bot.dynamic import COLUMNS, SIGNALS


def raw_state(D):
    q = pd.Series(D.spy)
    month = np.full(D.W, np.nan)
    for w in range(4, D.W):
        i = D.i[D.start[w] : D.start[w + 1]]
        if len(i):
            month[w] = np.std(np.prod([1 + np.nan_to_num(D.week[w - k][i]) for k in range(1, 5)], axis=0) - 1)
    return np.column_stack([(q / q.rolling(200).mean() - 1).values[D.rows], np.log(q).diff().rolling(63).std().values[D.rows], month])


def table():
    D = Data(20, True, True)
    cols = [D.names.index(s) for s in SIGNALS]
    X = D.X
    D.X = X[:, cols]
    XX, Xy, n = rd.moments(D)
    D.X = X
    a, b = np.triu_indices(len(SIGNALS))
    done = D.rows + 20 < len(D.dates)
    return pd.DataFrame(np.column_stack([D.week_date.strftime("%Y%m%d").astype(int), n, raw_state(D), XX[:, a, b], Xy])[done], columns=COLUMNS), D


if __name__ == "__main__":
    t, _ = table()
    np.savez_compressed(sys.argv[1], session=t["session"].to_numpy(np.int32), values=t[COLUMNS[1:]].to_numpy(np.float32))
    print(len(t), "weeks", int(t.session.iloc[0]), "to", int(t.session.iloc[-1]))
