"""The same long-trend rule on the 28-year panel (companies that still trade, so compare with the average stock of the same panel)."""
import numpy as np,pandas as pd
from rounds import nw
P=np.load('../data/panel95.npz',allow_pickle=True); z=np.load('../data/rounds.npz',allow_pickle=True); print({k:P[k].shape for k in P.files if k in('c','valid','dates')},[k for k in z.files][:20])
d=pd.DatetimeIndex(P['dates']); zd=pd.DatetimeIndex(z['dates']) if 'dates' in z.files else d; V=P['valid']; C=pd.DataFrame(np.where(V,P['c'],np.nan).astype(np.float32)).ffill().values; R=C[1:]/C[:-1]-1; R=np.vstack([np.zeros((1,C.shape[1]),np.float32),R]); R[~np.isfinite(R)]=0; bad=(R>3).sum(); R[R>3]=0; print('days above +300%% set to zero: %d'%bad)
rows=z['rows']; W=len(rows); st=np.searchsorted(z['w'],np.arange(W+1)); I,cost=z['i'],z['cost']; assert len(zd)==len(d); spy=pd.Series(z['spy'].astype(float)).pct_change().fillna(0).values
rank=lambda v:pd.Series(v).replace([np.inf,-np.inf],np.nan).rank(pct=True).values-.5
wk=np.flatnonzero(np.diff(st)>0); wk=wk[rows[wk]>=252]; per=d[rows[wk]].to_period('M'); F0=wk[np.r_[True,per[1:]!=per[:-1]]]; N=C.shape[1]; best={}
def order(w):
    if w not in best:
        t=rows[w]; i=I[st[w]:st[w+1]]; c=C[t-252:t+1][:,i]; m=np.array([rank(c[-22]/c[0]-1),rank(c[-1]/np.nanmean(c[-200:],0)),rank(c[-1]/np.nanmax(c,0))]); v=np.where(np.isfinite(m).all(0),m.mean(0),-9); best[w]=i[np.argsort(-v,kind='stable')]
    return best[w]
def sim(weeks,k=30,keep=150):
    r=np.zeros(len(d)); held=np.zeros(0,int); w0=np.zeros(N)
    for q,w in enumerate(weeks):
        i=I[st[w]:st[w+1]]
        if k is None: now=i
        else: b=order(w)[:keep]; stay=held[np.isin(held,b)]; now=np.r_[stay,b[~np.isin(b,stay)][:k-len(stay)]].astype(int)
        tg=np.zeros(N); tg[now]=1/len(now); cs=np.full(N,.0025); cs[i]=cost[st[w]:st[w+1]]; a=rows[w]+2; e=min(len(d),rows[weeks[q+1]]+2) if q+1<len(weeks) else len(d); G=np.cumprod(1+R[a:e][:,now],0); v=G.mean(1); x=np.r_[1,v]; r[a:e]=x[1:]/x[:-1]-1
        if k and e>a: r[a]-=(np.abs(tg-w0)*cs).sum(); w0=np.zeros(N); w0[now]=G[-1]/G[-1].sum()
        held=now
    return r
def perf(x,a,b): x=x[(d>=a)&(d<=b)]; e=np.cumprod(1+x); return 100*(e[-1]**(252/len(x))-1),100*(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min()
def diff(x,y,a,b): m=(d>=a)&(d<=b); g=np.arange(m.sum())//5; return pd.Series(np.log1p(x[m])-np.log1p(y[m])).groupby(g).sum().values
if __name__=='__main__':
    avg=sim(F0,None); X={'month start':sim(F0)}
    for k in (1,2,3): X[f'{k} weeks later']=sim(np.array([min(w+k,wk[-1]) for w in F0]))
    x4=np.mean([v for v in X.values()],0); X['all four, a quarter each']=x4; print('from',d[rows[wk[0]]].date())
    for a,b in (('1999-01-01','2005-12-31'),('2006-01-01','2012-12-31'),('2013-01-01','2019-06-30'),('1999-01-01','2019-06-30'),('2006-01-01','2019-06-30'),('2019-07-01','2026-12-31')):
        print(a[:4],b[:7],'average %.1f/%.0f SPY %.1f/%.0f'%(*perf(avg,a,b),*perf(spy,a,b)),{n:'%.1f/%.0f (-avg %.1f t %.1f)'%(*perf(v,a,b),5200*(e:=diff(v,avg,a,b)).mean(),nw(e)) for n,v in X.items() if n in('month start','all four, a quarter each')})
