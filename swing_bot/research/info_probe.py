"""What is behind S+ (simple average of the nine new signals, 50 stocks, sold only when out of the best 200)? Exploratory: every stage is already open."""
import numpy as np,pandas as pd,info_rounds as I
from rounds import cohorts,buffered,nw,top
D=I.Info(); P=dict(np.load('../data/info_pred.npz')); d=D.week_date; q=(d>='2019-07-01'); base=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False); spy=np.r_[D.spy[D.rows[1:]]/D.spy[D.rows[:-1]]-1,np.nan]
new=D.names[:9]; live=d[D.w]>=I.HALVES[0]
def S(names,drop=()): return np.where(live,D.X[:,[D.names.index(n) for n in names if n not in drop]].sum(1),np.nan)
def line(tag,r):
    e=r-base; o=[f'{tag:26s} excess {5200*np.nanmean(e[q]):5.1f} t {nw(e[q]):5.2f} | stages']
    for a,b in I.STAGES.values(): k=(d>=a)&(d<=b); o.append(f'{5200*np.nanmean(e[k]):6.1f}')
    ok=q&np.isfinite(r)&np.isfinite(spy); x=np.column_stack([np.ones(ok.sum()),spy[ok]]); b=np.linalg.lstsq(x,r[ok],rcond=None)[0]; u=r[ok]-x@b; al=u+b[0]; eq=np.cumprod(1+r[ok]); dd=(eq/np.maximum.accumulate(eq)-1).min(); yrs=ok.sum()/52.18; o.append(f'| CAGR {100*(eq[-1]**(1/yrs)-1):5.1f} drawdown {100*dd:5.0f} | against SPY: alpha {5200*b[0]:5.1f} t {nw(al):5.2f} beta {b[1]:4.2f}'); print(' '.join(o)); return e
r,b=buffered(D,P['S']); line('S+',r); print('weekly turnover %.0f%%'%(100*np.nanmean(b[q]))); line('average stock',base+0); s=np.where(np.isfinite(r),spy,np.nan); line('SPY',s)
for n in ('Sb','Gb'): line(n+'+',buffered(D,P[n])[0])
print('\nwithout one signal'); [line('without '+n,buffered(D,S(new,(n,)))[0]) for n in new]
print('\none signal'); [line('only '+n,buffered(D,np.where(live,D.X[:,D.names.index(n)]+1e-6*np.random.default_rng(1).random(len(D.w)),np.nan))[0]) for n in new]
rng=np.random.default_rng(5); R=[]
for k in range(200):
    # random but equally sticky scores: a fixed random number per stock plus weekly noise
    f=rng.normal(size=D.N)[D.i]+0.45*rng.normal(size=len(D.w)); x,bb=buffered(D,np.where(live,f,np.nan)); e=(x-base)[q]; R.append((5200*np.nanmean(e),nw(e),100*np.nanmean(bb[q])))
R=np.array(R); print('\n200 random sticky portfolios: excess mean %.1f sd %.1f, best %.1f, turnover %.0f%%; share above S+ (6.3): %.1f%%; share with t above 2.39: %.1f%%'%(R[:,0].mean(),R[:,0].std(),R[:,0].max(),R[:,2].mean(),100*(R[:,0]>6.3).mean(),100*(R[:,1]>2.39).mean()))
