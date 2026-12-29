"""Third protocol: weekly rotation between ETFs.   python sector_rounds.py 1 [2 3]  opens only the given stages"""
import sys
import numpy as np,pandas as pd
from dec import decision_mask
from sector_data_groups import G
from rounds import nw
P=pd.read_pickle('../data/etf_panel.pkl'); DATES=P.index; C=P.xs('c',axis=1,level=1).ffill(limit=5); O=P.xs('o',axis=1,level=1); RF=(C['^IRX'].ffill().shift(1)/100/252).values; DEC=np.flatnonzero(decision_mask(DATES))
STAGES={1:('2002-01-01','2009-12-31'),2:('2010-01-01','2017-12-31'),3:('2018-01-01','2026-12-31')}; START=dict(sectors='2002-01-01',assets='2007-01-01',industries='2007-01-01')
BASE=['M12','M6','M3','MA','RM','LV','REV']; K=3; COST=.0005; WARM=pd.Timestamp('1999-12-01')
class Group:
    def __init__(s,name):
        s.name=name; s.syms=G[name]; c=C[s.syms]; o=O[s.syms]; s.c=c.values; r=c.pct_change(fill_method=None); s.night=np.nan_to_num((o/c.shift(1)-1).values); s.day=np.nan_to_num((c/o-1).values); s.night=np.where(np.isfinite(o.values),s.night,np.nan_to_num(r.values)); ok=(c.notna().cumsum()>=253)&c.notna(); s.ok=ok.values
        m=lambda a,b=0:(c.shift(b)/c.shift(a)-1).where(ok); vol=r.rolling(126).std().where(ok); rk=lambda x:x.rank(axis=1,pct=True)
        s.sig={'M12':m(252,21),'M6':m(126),'M3':m(63),'MA':(rk(m(21))+rk(m(63))+rk(m(126))+rk(m(252)))/4,'RM':m(252)/vol,'LV':-vol,'REV':-m(21)}; s.up=(c>c.rolling(200).mean()).values; s.dec=[t for t in DEC if s.ok[t].sum()>=6]
        cent=lambda x:np.nan_to_num((rk(x)-.5).values); s.X=np.stack([cent(s.sig[k]) for k in ('M12','M6','M3','LV','REV')],-1); f=(c.shift(-20)/c-1).where(ok); s.Y=cent(f)
        s.R={}; s.Wt={}
        for k in BASE: s.add(k,lambda t,k=k:s.sig[k].values[t])
        s.add('L',s.learn())
        s.add('D',s.menu())
        s.add('E',s.mix())          # after stage 1: the average rank of all seven rules
    def pick(s,score,t):
        x=np.where(s.ok[t],score,np.nan); w=np.zeros(len(s.syms)); g=np.argsort(-np.nan_to_num(x,nan=-1e9),kind='stable')[:K]; g=g[np.isfinite(x[g])]; w[g]=1/K; return w
    def add(s,name,score):
        a=[s.pick(score(t),t) if score(t) is not None else np.zeros(len(s.syms)) for t in s.dec]; s.R[name]=s.sim(a); s.R[name+'T']=s.sim([w*s.up[t] for w,t in zip(a,s.dec)])
    def sim(s,targets,dec=None):
        """average of the last four weekly targets, traded at the next open; the rest is in T-bills"""
        dec=dec or s.dec; T,N=s.c.shape; tr=np.zeros((T+1,N)); ch=np.zeros(T+1); q=np.array(targets); w=pd.DataFrame(q).rolling(4,min_periods=1).mean().values; old=np.zeros(N); W=np.zeros((T,N))
        for k,t in enumerate(dec): e=dec[k+1] if k+1<len(dec) else T-1; W[t+1:e+1]=w[k]
        prev=np.vstack([np.zeros((1,N)),W[:-1]]); r=(1+(prev*s.night).sum(1))*(1+(W*s.day).sum(1))-1+(1-W.sum(1))*np.nan_to_num(RF)-np.abs(W-prev).sum(1)*COST; s.last=W; return r
    def learn(s,years=5):
        n=len(s.dec); xx=np.array([s.X[t].T@s.X[t] for t in s.dec]); xy=np.array([s.X[t].T@s.Y[t] for t in s.dec]); m=np.array([s.ok[t].sum() for t in s.dec]); d=np.array(s.dec); pos={t:i for i,t in enumerate(s.dec)}
        def f(t):
            q=(d+20<=t)&(d>t-252*years)
            if q.sum()<100: return None
            return s.X[t]@np.linalg.solve(xx[q].sum(0)/m[q].sum()+.01*np.eye(5),xy[q].sum(0)/m[q].sum())
        return f
    def mix(s):
        a=np.nanmean(np.stack([s.sig[k].rank(axis=1,pct=True).values for k in BASE]),0); return lambda t:a[t]
    def menu(s,years=3):
        cum={k:np.cumsum(np.log1p(s.R[k])) for k in BASE}
        def f(t):
            a=t-252*years
            if a<s.dec[0]: return None
            return s.sig[max(BASE,key=lambda k:cum[k][t]-cum[k][a])].values[t]
        return f
SPY=(1+np.nan_to_num((O['SPY']/C['SPY'].shift(1)-1).values))*(1+(C['SPY']/O['SPY']-1).values)-1
def stat(r,a,b):
    q=(DATES>=a)&(DATES<=b); r,m,f=r[q],SPY[q],np.nan_to_num(RF[q]); e=np.cumprod(1+r); y=len(r)/252; wk=np.arange(len(r))//5; W=lambda x:pd.Series(np.log1p(x)).groupby(wk).sum().values; x,z=W(r)-W(f),W(m)-W(f); beta=np.cov(x,z)[0,1]/z.var(ddof=1); u=x-beta*z
    return {'CAGR':100*(e[-1]**(1/y)-1),'maxDD':100*(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min(),'sharpe':x.mean()/x.std()*52.**.5 if x.std()>0 else 0,'beta':beta,'alpha':5200*u.mean(),'t':nw(u,8)}
def table(g,stages):
    a=max(pd.Timestamp(STAGES[min(stages)][0]),pd.Timestamp(START[g.name])); b=STAGES[max(stages)][1]; q=(DATES>=a)&(DATES<=b); ew=g.sim([np.where(g.ok[t],1/g.ok[t].sum(),0) for t in g.dec]); return pd.DataFrame({k:stat(v,a,b) for k,v in (g.R|{'equal weight':ew,'SPY':SPY}).items()}).T.sort_values('t',ascending=False),a
if __name__=='__main__':
    S=[int(x) for x in sys.argv[1:]]
    for n in ('sectors','assets','industries'):
        g=Group(n)
        for st in ([[k] for k in S]+([S] if len(S)>1 else [])): t,a=table(g,st); print(f'\n{n}, stage {st}: {a.date()} to {STAGES[max(st)][1]}\n'+t.round({'CAGR':1,'maxDD':0,'sharpe':2,'beta':2,'alpha':1,'t':2}).to_string())
