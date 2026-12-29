"""The information composite inside the bot: how many positions, which exits? $10k, $1 an order, July 2019 to Dec 2026, exploratory.
'leave' = the weekly decision also sells a stock that is no longer among the best 200."""
import numpy as np,pandas as pd,info_rounds as I
from rounds import cohorts,buffered,nw,top
from engine2 import books
D=I.Info(); P=dict(np.load('../data/info_pred.npz')); bot=I.Bot(D); spy=pd.Series(D.spy,D.dates)
def run(p,a,b,k=50,keep=200,slots=15,sm=5.,tm=10.,tr=5.,maxd=60,n=1,cap=1e4,comm=1.):
    t0,t1=np.searchsorted(D.dates,pd.Timestamp(a)),np.searchsorted(D.dates,pd.Timestamp(b),side='right'); T=t1-t0; q=slice(t0,t1); S,c,R=np.full((T,D.N),np.nan),np.full((T,D.N),.0025,np.float32),np.zeros((T,D.N),bool)
    for w in np.flatnonzero((D.rows>=t0)&(D.rows<t1)):
        t=D.rows[w]-t0; al=np.arange(D.start[w],D.start[w+1])
        if not len(al): continue
        r=al if p is None else top(D,p,w,k); S[t,D.i[r]]=1. if p is None else p[r]; c[t,D.i[al]]=D.cost[al]
        if keep and p is not None: R[t]=True; R[t,D.i[top(D,p,w,keep)]]=False
    x=books(bot.O[q],bot.H[q],bot.L[q],np.nan_to_num(bot.C[q]),bot.A[q],bot.V[q],R,bot.hair,c,S,bot.dec[q].copy(),0,T,slots,sm,tm,tr,maxd,0.,1.,slots,np.zeros(T),comm,cap,0 if p is not None else 1,np.arange(n),9000); return x
def stats(eq): y=len(eq)/252; return 100*((eq[-1]/eq[0])**(1/y)-1),100*(eq/np.maximum.accumulate(eq)-1).min()
H=[(f'{y}-{h}-01',f'{y}-{e}') for y in range(2019,2027) for h,e in (('01','06-30'),('07','12-31'))][1:]
if __name__=='__main__':
    rnd=np.array([100*(run(None,*h,n=200)[0][:,-1].mean()/1e4-1) for h in H]); s=np.array([100*(spy[h[0]:h[1]].iloc[-1]/spy[:h[0]].iloc[-1]-1) for h in H]); x=spy['2019-07-01':]; print('SPY CAGR %.1f drawdown %.0f'%stats(x.values)); q=run(None,'2019-07-01','2026-12-28',n=200)[0]; z=np.array([stats(e) for e in q]); print('random 15 of 1000, same stop/target: median CAGR %.1f (5%%-95%%: %.1f to %.1f) drawdown %.0f'%(np.median(z[:,0]),*np.percentile(z[:,0],[5,95]),np.median(z[:,1])))
    out=[]
    for name in ('S','Sb','Gb'):
        p=P[name]
        for tag,kw in {'15, bot rules now':dict(keep=0),'15 + leave':dict(maxd=9999),'20 + leave':dict(maxd=9999,slots=20),'30 + leave':dict(maxd=9999,slots=30),'50 + leave':dict(maxd=9999,slots=50),'15 + leave, no stop/target':dict(maxd=9999,sm=50.,tm=0.,tr=0.),'30 + leave, no stop/target':dict(maxd=9999,slots=30,sm=50.,tm=0.,tr=0.),'50 + leave, no stop/target':dict(maxd=9999,slots=50,sm=50.,tm=0.,tr=0.),'50, no stop, no $1':dict(maxd=9999,slots=50,sm=50.,tm=0.,tr=0.,comm=0.)}.items():
            e=run(p,'2019-07-01','2026-12-28',**kw); c=stats(e[0][0]); g=[stats(e[0][0][(D.dates[D.dates>='2019-07-01']>=a)&(D.dates[D.dates>='2019-07-01']<=b)])[0] for a,b in I.STAGES.values()]; h=np.array([100*(run(p,*u,**kw)[0][0,-1]/1e4-1) for u in H]); out.append((name,tag,round(c[0],1),round(c[1]),*[round(v,1) for v in g],int(e[7][0]),round(2*(h-rnd).mean(),1),round((h-rnd).mean()/(h-rnd).std(ddof=1)*len(h)**.5,1),int((h>rnd).sum()),round(2*(h-s).mean(),1)))
    print(pd.DataFrame(out,columns=['score','rule','CAGR','maxDD','stage1','stage2','stage3','trades','half-years: -random/yr','t','wins of 15','-SPY/yr']).to_string(index=False)); print('SPY by stage',[round(stats(spy[a:b].values)[0],1) for a,b in I.STAGES.values()])
