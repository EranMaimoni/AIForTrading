"""Event-level and portfolio-level simulators. Conventions:
* signals are known at the close of day t, entries fill at the open of t+1
* stop and target are live from the entry day; if both are touched on one day the STOP is assumed first
* a gap through the stop fills at the open (worse than the stop), a gap through the target fills at the open
* time/rule exits are decided at a close and fill at the next open
* when a stock stops trading while held, the exit is the last close times (1-delist_haircut[i])
"""

import numpy as np, numba as nb

NOEXIT, STOP, TARGET, TIME, RULE, DELIST, OPENEND = 0, 1, 2, 3, 4, 5, 6


@nb.njit(cache=True)
def _next_valid(valid, d, i, T, maxgap=10):
    for k in range(d, min(T, d + maxgap)):
        if valid[k, i]:
            return k
    return -1


@nb.njit(cache=True, parallel=True)
def sim_events(O, H, L, C, A, valid, rule, hair, cost, et, ei, sm, tm, tr, maxd):
    """one independent trade per signal. sm: stop in ATR, tm: target in ATR (0=none), tr: trailing in ATR (0=none)"""
    n = len(et)
    T = O.shape[0]
    gross = np.full(n, np.nan)
    net = np.full(n, np.nan)
    why = np.zeros(n, np.int8)
    xt = np.full(n, -1, np.int64)
    mfe = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    for k in nb.prange(n):
        t = et[k]
        i = ei[k]
        e = t + 1
        if e >= T or not valid[e, i]:
            continue
        px = O[e, i]
        a = A[t, i]
        if not (px > 0) or not (a > 0):
            continue
        stop = px - sm * a if sm > 0 else -1.0
        tgt = px + tm * a if tm > 0 else np.inf
        xp = np.nan
        w = NOEXIT
        d = e
        hh = px
        ll = px
        lastc = px
        last = e
        hc = px
        while True:
            if d >= T:
                xp = lastc
                w = OPENEND
                d = T - 1
                break
            if not valid[d, i]:
                nv = _next_valid(valid, d, i, T)
                if nv < 0:
                    if d + 10 >= T:
                        xp = lastc
                        w = OPENEND
                    else:
                        xp = lastc * (1 - hair[i])
                        w = DELIST
                    d = last
                    break
                d = nv
            o = O[d, i]
            h = H[d, i]
            l = L[d, i]
            c = C[d, i]
            if d > e:
                if o <= stop:
                    xp = o
                    w = STOP
                    ll = min(ll, o)
                    break
                if o >= tgt:
                    xp = o
                    w = TARGET
                    hh = max(hh, o)
                    break
            if l <= stop:
                xp = stop
                w = STOP
                ll = min(ll, stop)
                break
            if h >= tgt:
                xp = tgt
                w = TARGET
                hh = max(hh, tgt)
                break
            hh = max(hh, h)
            ll = min(ll, l)
            lastc = c
            last = d
            hc = max(hc, c)
            if (d - e + 1) >= maxd or rule[d, i]:
                w = TIME if (d - e + 1) >= maxd else RULE
                nv = _next_valid(valid, d + 1, i, T)
                if nv < 0:
                    xp = c if d + 10 >= T else c * (1 - hair[i])
                    w = OPENEND if d + 10 >= T else DELIST
                else:
                    xp = O[nv, i]
                    d = nv
                break
            if tr > 0:
                stop = max(stop, hc - tr * A[d, i])
            d += 1
        g = xp / px - 1
        gross[k] = g
        ci = cost[t, i]
        cx = ci if w != TARGET else ci * 0.5  # limit order at target: commission, no spread crossing
        net[k] = (1 + g) * (1 - cx) / (1 + ci) - 1
        why[k] = w
        xt[k] = d
        mfe[k] = hh / px - 1
        mae[k] = ll / px - 1
    return gross, net, why, xt, mfe, mae


@nb.njit(cache=True)
def sim_port(O, H, L, C, A, valid, rule, hair, cost, score, t0, t1, slots, sm, tm, tr, maxd, riskf, wmax, maxnew, rf, mincomm, eq0, regime):
    """score[t,i]: rank key of a signal at close t (nan = none). riskf>0: size=riskf*eq/stopdist capped wmax, else 1/slots"""
    T = O.shape[0]
    N = O.shape[1]
    P_i = np.full(slots, -1, np.int64)
    P_sh = np.zeros(slots)
    P_stop = np.zeros(slots)
    P_tgt = np.zeros(slots)
    P_e = np.zeros(slots, np.int64)
    P_px = np.zeros(slots)
    P_hc = np.zeros(slots)
    P_last = np.zeros(slots)
    P_flag = np.zeros(slots, np.int8)
    P_c0 = np.zeros(slots)
    P_miss = np.zeros(slots, np.int64)
    cash = eq0
    eq = np.full(T, np.nan)
    expo = np.zeros(T)
    maxtr = 200000
    tr_i = np.zeros(maxtr, np.int64)
    tr_e = np.zeros(maxtr, np.int64)
    tr_x = np.zeros(maxtr, np.int64)
    tr_r = np.zeros(maxtr)
    tr_w = np.zeros(maxtr, np.int8)
    tr_v = np.zeros(maxtr)
    ntr = 0
    pend_i = np.full(slots, -1, np.int64)
    pend_a = np.zeros(slots)
    npend = 0
    equity = eq0
    held = np.zeros(N, np.bool_)
    for d in range(t0, t1):
        cash *= 1 + rf[d]
        # exits at open
        for s in range(slots):
            i = P_i[s]
            if i < 0:
                continue
            if not valid[d, i]:
                P_miss[s] += 1
                if P_miss[s] >= 10:
                    xp = P_last[s] * (1 - hair[i])
                    cash += P_sh[s] * xp * (1 - P_c0[s]) - mincomm
                    tr_i[ntr] = i
                    tr_e[ntr] = P_e[s]
                    tr_x[ntr] = d
                    tr_r[ntr] = xp * (1 - P_c0[s]) / (P_px[s] * (1 + P_c0[s])) - 1
                    tr_w[ntr] = DELIST
                    tr_v[ntr] = P_sh[s] * P_px[s]
                    ntr += 1
                    P_i[s] = -1
                    held[i] = False
                continue
            P_miss[s] = 0
            o = O[d, i]
            xp = np.nan
            w = 0
            if P_flag[s] > 0:
                xp = o
                w = P_flag[s]
            elif o <= P_stop[s]:
                xp = o
                w = STOP
            elif o >= P_tgt[s]:
                xp = o
                w = TARGET
            if w > 0:
                cx = P_c0[s] if w != TARGET else P_c0[s] * 0.5
                cash += P_sh[s] * xp * (1 - cx) - mincomm
                tr_i[ntr] = i
                tr_e[ntr] = P_e[s]
                tr_x[ntr] = d
                tr_r[ntr] = xp * (1 - cx) / (P_px[s] * (1 + P_c0[s])) - 1
                tr_w[ntr] = w
                tr_v[ntr] = P_sh[s] * P_px[s]
                ntr += 1
                P_i[s] = -1
                held[i] = False
        # entries at open (decided last close)
        for p in range(npend):
            i = pend_i[p]
            if i < 0 or not valid[d, i] or held[i]:
                continue
            s = -1
            for q in range(slots):
                if P_i[q] < 0:
                    s = q
                    break
            if s < 0:
                break
            px = O[d, i]
            a = pend_a[p]
            c0 = cost[d - 1, i]
            if not (px > 0) or not (a > 0):
                continue
            dist = sm * a / px if sm > 0 else 0.2
            w_ = min(wmax, riskf / dist) if riskf > 0 else 1.0 / slots
            val = min(w_ * equity, max(0.0, cash - mincomm) / (1 + c0))
            if val < 0.25 * equity / slots:
                continue
            cash -= val * (1 + c0) + mincomm
            P_i[s] = i
            held[i] = True
            P_sh[s] = val / px
            P_px[s] = px
            P_e[s] = d
            P_stop[s] = px - sm * a if sm > 0 else -1.0
            P_tgt[s] = px + tm * a if tm > 0 else np.inf
            P_hc[s] = px
            P_last[s] = px
            P_flag[s] = 0
            P_c0[s] = c0
            P_miss[s] = 0
        npend = 0
        # intraday
        inv = 0.0
        free = 0
        for s in range(slots):
            i = P_i[s]
            if i < 0:
                free += 1
                continue
            if not valid[d, i]:
                inv += P_sh[s] * P_last[s]
                continue
            h = H[d, i]
            l = L[d, i]
            c = C[d, i]
            xp = np.nan
            w = 0
            if l <= P_stop[s]:
                xp = P_stop[s]
                w = STOP
            elif h >= P_tgt[s]:
                xp = P_tgt[s]
                w = TARGET
            if w > 0:
                cx = P_c0[s] if w != TARGET else P_c0[s] * 0.5
                cash += P_sh[s] * xp * (1 - cx) - mincomm
                tr_i[ntr] = i
                tr_e[ntr] = P_e[s]
                tr_x[ntr] = d
                tr_r[ntr] = xp * (1 - cx) / (P_px[s] * (1 + P_c0[s])) - 1
                tr_w[ntr] = w
                tr_v[ntr] = P_sh[s] * P_px[s]
                ntr += 1
                P_i[s] = -1
                held[i] = False
                free += 1
                continue
            P_last[s] = c
            P_hc[s] = max(P_hc[s], c)
            inv += P_sh[s] * c
            if d - P_e[s] + 1 >= maxd:
                P_flag[s] = TIME
                free += 1
            elif rule[d, i]:
                P_flag[s] = RULE
                free += 1
            elif tr > 0:
                P_stop[s] = max(P_stop[s], P_hc[s] - tr * A[d, i])
        equity = cash + inv
        eq[d] = equity
        expo[d] = inv / equity
        # choose entries for tomorrow
        k = min(free, maxnew)
        if k > 0 and regime[d] and d + 1 < t1:
            for _ in range(k):
                b = -1
                bs = -np.inf
                for i in range(N):
                    v = score[d, i]
                    if v == v and v > bs and not held[i]:
                        dup = False
                        for p in range(npend):
                            if pend_i[p] == i:
                                dup = True
                                break
                        if not dup:
                            b = i
                            bs = v
                if b < 0:
                    break
                pend_i[npend] = b
                pend_a[npend] = A[d, b]
                npend += 1
    # open positions are left marked to market
    return eq[t0:t1], expo[t0:t1], tr_i[:ntr], tr_e[:ntr], tr_x[:ntr], tr_r[:ntr], tr_w[:ntr], tr_v[:ntr]
