"""The live dynamic strategy (prices only) against the information composite, same data with delisted companies, same bot rules, $10k and $1 an order."""
import numpy as np,pandas as pd,info_rounds as I
from info_bot import D,P,bot,spy,run,stats,H
from engine2 import books
z=np.load('../data/info_live_dynamic.npz'); T,N=len(D.dates),D.N; S=np.full((T,N),np.nan,np.float32); S[z['t'],z['i']]=z['s']; o=np.load('../data/panel_info.npz',allow_pickle=True); dv=pd.DataFrame(o['dv']).rolling(21,min_periods=10).median().values; COST=np.where(dv>=2e8,.0005,np.where(dv>=5e7,.0010,np.where(dv>=2e7,.0015,.0025))).astype(np.float32); dec=np.zeros(T,bool); dec[z['days']]=True
def dyn(a,b,n=1,rnd=False,**kw):
    k=dict(slots=15,sm=5.,tm=10.,tr=5.,maxd=60)|kw; t0,t1=np.searchsorted(D.dates,pd.Timestamp(a)),np.searchsorted(D.dates,pd.Timestamp(b),side='right'); q=slice(t0,t1); s=S[q].astype(float).copy()
    if not rnd:
        for t in np.flatnonzero(dec[q]): x=s[t]; g=np.flatnonzero(np.isfinite(x)); keep=g[np.argsort(-x[g],kind='stable')[:50]]; y=np.full(N,np.nan); y[keep]=x[keep]; s[t]=y
    return books(bot.O[q],bot.H[q],bot.L[q],np.nan_to_num(bot.C[q]),bot.A[q],bot.V[q],np.zeros((t1-t0,N),bool),bot.hair,COST[q],s,dec[q].copy(),0,t1-t0,k['slots'],k['sm'],k['tm'],k['tr'],k['maxd'],0.,1.,k['slots'],np.zeros(t1-t0),1.,1e4,1 if rnd else 0,np.arange(n),9000)
if __name__=='__main__':
    per={'2019-07..2021':I.STAGES[1],'2022..2023':I.STAGES[2],'2024..2026':I.STAGES[3],'all':('2019-07-01','2026-12-31')}; out={}
    for n,h in per.items():
        r=np.array([stats(e) for e in dyn(*h,n=200,rnd=True)[0]]); c={'SPY':stats(spy[h[0]:h[1]].values),'random 15 (median)':tuple(np.median(r,0)),'random 95%':(np.percentile(r[:,0],95),np.nan),'dynamic, prices (2.0)':stats(dyn(*h)[0][0]),'information, 60 sessions':stats(run(P['S'],*h,keep=0)[0][0]),'information, sold when out of 200':stats(run(P['S'],*h,maxd=9999)[0][0])}; out[n]={k:f'{v[0]:.1f} / {v[1]:.0f}' for k,v in c.items()}
    print(pd.DataFrame(out).to_string())
    hy=lambda f:np.array([100*(f(*h)-1) for h in H]); d=hy(lambda a,b:dyn(a,b)[0][0,-1]/1e4); r=hy(lambda a,b:dyn(a,b,n=200,rnd=True)[0][:,-1].mean()/1e4); s=np.array([100*(spy[a:b].iloc[-1]/spy[:a].iloc[-1]-1) for a,b in H]); i=hy(lambda a,b:run(P['S'],a,b,maxd=9999)[0][0,-1]/1e4)
    for n,x in (('dynamic',d),('information',i)): print(n,'half-years: minus random %.1f/yr t %.1f wins %d of 15 | minus SPY %.1f/yr t %.1f wins %d'%(2*(x-r).mean(),(x-r).mean()/(x-r).std(ddof=1)*15**.5,(x>r).sum(),2*(x-s).mean(),(x-s).mean()/(x-s).std(ddof=1)*15**.5,(x>s).sum()))
