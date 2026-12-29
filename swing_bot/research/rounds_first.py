"""the exact live rule: best-ranked first instead of a random 15 of the 50"""
from rounds import *; from engine2 import books
D=Data(20); bot=Bot(D); P=dict(np.load('../data/live_candidates.npz')); Y=np.arange(1999,2027)
def best(p,a,b,k=50,sm=5.,tm=10.,tr=5.,maxd=60,slots=15):
    t0,t1=np.searchsorted(D.dates,pd.Timestamp(a)),np.searchsorted(D.dates,pd.Timestamp(b),side='right'); T=t1-t0; s=np.full((T,D.N),np.nan); c=np.full((T,D.N),.0025,np.float32)
    for w in np.flatnonzero((D.rows>=t0)&(D.rows<t1)): r=top(D,p,w,k); s[D.rows[w]-t0,D.i[r]]=p[r]; c[D.rows[w]-t0,D.i[r]]=D.cost[r]
    q=slice(t0,t1); return books(bot.O[q],bot.H[q],bot.L[q],np.nan_to_num(bot.C[q]),bot.A[q],bot.V[q],np.zeros((T,D.N),bool),np.zeros(D.N),c,s,bot.dec[q].copy(),0,T,slots,sm,tm,tr,maxd,0.,1.,slots,np.zeros(T),1.,1e4,0,np.arange(1),4000)[0][0]
rnd=np.array([100*(bot.run(lambda w:np.arange(D.start[w],D.start[w+1]),f'{y}-01-01',f'{y}-12-31',n=200)[:,-1].mean()/1e4-1) for y in Y])
for n in ('RU_without_season','R_(story)_all_14','RU_all_14_signals'):
    x=np.array([100*(best(P[n],f'{y}-01-01',f'{y}-12-31')[-1]/1e4-1) for y in Y]); d=x-rnd; q=Y>=2006
    print(n,'best first: minus random by stage',[round(d[(Y>=a)&(Y<=b)].mean(),1) for a,b in STAGES.values()],f'all {d.mean():+.1f} t {d.mean()/d.std(ddof=1)*28**.5:.1f} wins {(d>0).sum()}/28 | since 2006 {d[q].mean():+.1f} t {d[q].mean()/d[q].std(ddof=1)*21**.5:.1f}'); print('   ',dict(zip(Y.tolist(),d.round(0).astype(int).tolist())))
