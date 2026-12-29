"""No result here: destroying every price after a date must not change any earlier position; a score that knows the future must win."""
import numpy as np,pandas as pd,sector_rounds as S
g=S.Group('sectors'); keep={}
for k in ('M12','L','D','E'): 
    g2=None
cut=int(S.DATES.searchsorted(pd.Timestamp('2007-06-29'))); names=('M12','REV','L','D','E')
def pos(G): out={}; f={'M12':lambda t:G.sig['M12'].values[t],'REV':lambda t:G.sig['REV'].values[t],'L':G.learn(),'D':G.menu(),'E':G.mix()}; return {k:np.array([G.pick(f[k](t),t) for t in G.dec if t<=cut and f[k](t) is not None]) for k in names}
a=pos(g); rng=np.random.default_rng(0); shock=np.exp(np.cumsum(rng.normal(0,.03,(len(S.DATES)-cut-1,S.C.shape[1])),0)); S.C.iloc[cut+1:]=S.C.iloc[cut+1:].values*shock; S.O.iloc[cut+1:]=S.O.iloc[cut+1:].values*shock; b=pos(S.Group('sectors')); print({k:(a[k].shape==b[k].shape and bool(np.allclose(a[k],b[k]))) for k in names})
