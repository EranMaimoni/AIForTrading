"""Exploratory: where should the idle money of the trader wait? SPY, treasury bills (BIL), or SPY only above its 200-day average."""
import sys,pickle,dataclasses,numpy as np,pandas as pd,trader_rounds as R
from trader_rounds import T,d
from concurrent.futures import ProcessPoolExecutor
ALL=('2019-07-01','2026-12-28')
def f(a):
    mode,span=a; X=pickle.load(open('../data/trader_x.pkl','rb')); SP=pickle.load(open('../data/trader_spy.pkl','rb')); bil,up=pickle.load(open('../data/trader_bil.pkl','rb')); one=np.ones(len(d))
    for s in T.SLEEVES.values(): s['rules']=dataclasses.replace(s['rules'],commission=2.5)
    T.COMMISSION=2.5; use=SP
    if mode=='bills': use=(bil,one); T.COMMISSION=0.; T.SPY_COST=0.
    if mode=='trend': use=(np.where(up,SP[0],bil),np.where(up,SP[1],1.))
    idle=[]; old=T.Sleeve._opened
    def op(b): idle.append((b.name,b.cash/max(b.equity,1))); old(b)
    T.Sleeve._opened=op; e,tr=R.simulate(X,R.Bars(),use,None,*span,capital=5e4); T.Sleeve._opened=old; y=e.sum(axis=1)/5e4
    return mode,span,y,pd.DataFrame(idle,columns=['s','x']).groupby('s').x.mean().round(2).to_dict(),len(tr)
if __name__=='__main__':
    from bot.prices import fetch
    b=fetch('BIL','2018-12-01','2026-12-29'); bil=(b.close*b.factor).pct_change().reindex(d).fillna(0).values+1; s=fetch('SPY','2017-06-01','2026-12-29'); c=s.close*s.factor; up=(c>c.rolling(200).mean()).shift(1).reindex(d).fillna(True).astype(bool).values; pickle.dump((bil,up),open('../data/trader_bil.pkl','wb'))
    J=[(m,s) for s in(ALL,R.A0,R.B0) for m in('spy','bills','trend')]; P={'crash 2020':('2020-02-19','2020-03-23'),'2022':('2022-01-01','2022-12-31')}
    with ProcessPoolExecutor(4) as p:
        for m,s,y,i,n in p.map(f,J):
            q=pd.Series(R.spyline(s),y.index); print(s[0][:4],s[1][:4],f'{m:6} %.1f/%.0f against SPY %+.1f t %.2f'%(*R.stat(y.values),*R.against(y.values,q.values)),'| SPY %.1f/%.0f'%R.stat(q.values),'| trades',n,'idle',i if m=='spy' else '',{k:(round(100*(y[a:b].iloc[-1]/y[a:b].iloc[0]-1)),round(100*(q[a:b].iloc[-1]/q[a:b].iloc[0]-1))) for k,(a,b) in P.items()} if s==ALL else '')
