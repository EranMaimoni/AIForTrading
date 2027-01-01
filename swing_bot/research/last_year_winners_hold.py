"""Protocol 31: one, three or five of last year's winners; sell every year, or only what fell in the year. After Israeli tax.

Uses the lists, the prices and the hand-entered returns of last_year_winners_tax.py.
"""
import contextlib
import io
import sys

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import last_year_winners_tax as W

W.HAND |= {(1999, "DELL"): -0.658, (2004, "AV"): -0.38, (2010, "XL"): -0.075, (2009, "FDO"): 0.81, (2010, "FDO"): 0.175, (2011, "FDO"): 0.115, (2012, "FDO"): 0.04, (2013, "FDO"): 0.24, (2014, "FDO"): -0.04,
           (2023, "HES"): -0.065, (2015, "EA"): 0.146, (2016, "EA"): 0.334, (2017, "EA"): -0.249, (2022, "MRO"): -0.09, (2012, "COG"): 0.56, (2013, "COG"): -0.235}
GONE = {(2012, "S"), (2014, "AGN"), (2014, "FDO"), (2015, "CVC")}                     # bought by another company in the next year
C, FEE = W.CAPITAL, W.FEE


def run(years, lists, slots, hold, filtered, tax=0.25):
    """Value after tax at every year end as if everything were sold, orders, and the largest share of one stock."""
    held, idle, basis, loss, orders, path, big = {}, C, C, 0.0, 0, [C], 0.0          # held: stock -> [value, paid]; idle: the index
    def pay(value, paid, loss):
        gain = value - paid
        if gain <= 0: return value, loss - gain
        use = min(gain, loss)
        return value - tax * (gain - use), loss - use
    last = {}
    for y in years:
        out = [k for k in held if not hold or last[k] < 0 or (y - 1, k) in GONE]
        for k in sorted(out, key=lambda k: held[k][0] - held[k][1]):                   # losses first, as in one tax year
            v, loss = pay(held[k][0] - FEE, held[k][1], loss); idle += v; basis += v; orders += 1; del held[k]
        new = [k for k in lists[y] if k not in held][: slots - len(held)] if W.above[y] or not filtered else []
        if new and idle > 1:
            whole = len(new) + len(held) == slots
            part = (idle if whole else idle * len(new) / (slots - len(held)))
            share = part / idle; v, loss = pay(part - FEE, basis * share, loss) if idle > basis * 1.0001 else (part, loss)
            idle, basis = idle - part, basis * (1 - share)
            for k in new: held[k] = [v / len(new) - FEE, v / len(new) - FEE]; orders += 1
        for k in held: last[k] = W.after(y, k); held[k][0] *= 1 + last[k]
        idle *= 1 + W.index[y]
        total, l = 0.0, loss
        for v, p in sorted([tuple(x) for x in held.values()] + [(idle, basis)], key=lambda x: x[0] - x[1]):
            z, l = pay(v, p, l); total += z
        path.append(total)
        if held: big = max(big, max(x[0] for x in held.values()) / (sum(x[0] for x in held.values()) + idle))
    return np.array(path), orders, big, held


def show(title, years, lists, sizes):
    n, base = len(years), run(years, lists, 0, True, True)[0][-1]
    print(f"\n{title}\nindex {100 * ((base / C) ** (1 / n) - 1):.1f}%")
    for s in sizes:
        for hold in (False, True):
            for f in (False, True):
                p, o, big, held = run(years, lists, s, hold, f)
                spread = []
                for start in range(n - 4):                                             # started in another year
                    a, b = run(years[start:], lists, s, hold, f)[0][-1], run(years[start:], lists, 0, True, True)[0][-1]; spread.append(a > b)
                print(f"{s} {'sell losers' if hold else 'sell all   '} {'+200' if f else '    '} {100 * ((p[-1] / C) ** (1 / n) - 1):6.1f}% a year, {p[-1]:12,.0f}$ | worst year-end fall {100 * (p / np.maximum.accumulate(p) - 1).min():4.0f}% | orders {o:3} | largest stock {100 * big:.0f}% | ahead for {sum(spread)} of {len(spread)} starting years | holds {' '.join(held)}")


one = {y: [v] for y, v in W.TOP1.items()}
show("2013-2026", list(range(2012, 2026)), W.TOP5, (1, 3, 5))
show("2013-2026 without spin-offs", list(range(2012, 2026)), W.whole, (3, 5))
show("1998-2026, one", list(range(1997, 2026)), one, (1,))
show("2013-2021", list(range(2012, 2021)), W.TOP5, (1, 3, 5))
