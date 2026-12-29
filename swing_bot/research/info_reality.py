"""How surprising is the best of the 14 versions that were fixed in advance, if none of them had an edge? Block bootstrap of the weekly excess returns."""
import numpy as np,pandas as pd,info_rounds as I
from rounds import cohorts,buffered,nw,top
D=I.Info(); P=dict(np.load('../data/info_pred.npz')); d=D.week_date; base=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False); E={}
for n in ('S','L','W','N','SP','LP','WP'):
    p=P[n]; E[n]=cohorts(D,lambda w:top(D,p,w) if np.isfinite(p[D.start[w]:D.start[w+1]]).any() else None,True)-base; E[n+'+']=buffered(D,p)[0]-base
e=pd.DataFrame(E,index=d)[d>='2019-07-01'].dropna(); t=e.apply(nw); print(t.round(2).sort_values(ascending=False).to_dict()); x=(e-e.mean()).values; n=len(x); rng=np.random.default_rng(0); B=4000; L=13; M=np.zeros(B)
def fast(y,lag=12):
    m=y.mean(0); u=y-m; v=(u*u).sum(0)/n
    for k in range(1,lag+1): v=v+2*(1-k/(lag+1))*(u[k:]*u[:-k]).sum(0)/n
    return m/np.sqrt(np.maximum(v,1e-12)/n)
for b in range(B): s=rng.integers(0,n,n//L+1); i=((s[:,None]+np.arange(L))%n).ravel()[:n]; M[b]=fast(x[i]).max()
print('best t %.2f; chance of at least that much for the best of 14 without any edge: %.0f%%; for one version chosen in advance: %.1f%%'%(t.max(),100*(M>=t.max()).mean(),100*np.mean([fast(x[((rng.integers(0,n,n//L+1)[:,None]+np.arange(L))%n).ravel()[:n]])[list(E).index('S+')]>=t['S+'] for _ in range(2000)])))
