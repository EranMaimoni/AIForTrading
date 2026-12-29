"""try to break the live candidate: start dates, number of stocks, exits, hidden market risk, continuous runs against SPY"""
import sys; sys.argv=['x']
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from rounds_first import *
p=P['RU_without_season']; spy=pd.Series(D.spy,D.dates)
def ret(e): return np.diff(np.r_[1e4,e])/np.r_[1e4,e][:-1]
def cagr(e): return 100*((e[-1]/1e4)**(252/len(e))-1)
def dd(e): x=np.r_[1e4,e]; return 100*(x/np.maximum.accumulate(x)-1).min()
print('continuous run per stage from different start months: CAGR of the book (SPY from the same day)')
for (a,b) in STAGES.values():
    o=[]
    for m in (1,3,5,7,9,11):
        e=best(p,f'{a}-{m:02d}-01',f'{b}-12-31'); s=spy[(spy.index>=f'{a}-{m:02d}-01')&(spy.index.year<=b)]; o.append(f'{cagr(e):.0f} ({100*((s.iloc[-1]/s.iloc[0])**(252/len(s))-1):.0f})')
    e=best(p,f'{a}-01-01',f'{b}-12-31'); s=spy[(spy.index.year>=a)&(spy.index.year<=b)]; print(a,b,o,'max drawdown',round(dd(e)),'| SPY',round(100*(s/s.cummax()-1).min()))
print('\nyears 2006-2026, minus random, by setting'); q=Y>=2006
def test(n,**k):
    x=np.array([100*(best(p,f'{y}-01-01',f'{y}-12-31',**k)[-1]/1e4-1) for y in Y]); d=x-rnd; print(f'{n:26s} all {d.mean():+.1f} (t {d.mean()/d.std(ddof=1)*28**.5:.1f}) | since 2006 {d[q].mean():+.1f} (t {d[q].mean()/d[q].std(ddof=1)*21**.5:.1f}) by stage',[round(d[(Y>=a)&(Y<=b)].mean(),1) for a,b in STAGES.values()],flush=True)
for s in (5,10,15,20,30,50): test(f'{s} stocks',slots=s,k=max(50,s))
for n,k in {'stop 3 target 6':dict(sm=3.,tm=6.,tr=3.),'stop 8 no target':dict(sm=8.,tm=0.,tr=8.),'20 sessions':dict(maxd=20),'120 sessions':dict(maxd=120),'time only':dict(sm=0.,tm=0.,tr=0.)}.items(): test(n,**k)
print('\nhidden market risk: daily returns against SPY and against the average random book')
for a,b in list(STAGES.values())+[(2006,2026)]:
    e=np.concatenate([ret(best(p,f'{y}-01-01',f'{y}-12-31')) for y in range(a,b+1)]); r=np.concatenate([np.mean([ret(x) for x in bot.run(lambda w:np.arange(D.start[w],D.start[w+1]),f'{y}-01-01',f'{y}-12-31',n=40)],0) for y in range(a,b+1)]); s=spy.pct_change()[(spy.index.year>=a)&(spy.index.year<=b)].values
    for n,f in (('SPY',s),('random',r)): X=np.c_[np.ones(len(f)),f]; B=np.linalg.lstsq(X,e,rcond=None)[0]; u=e-X@B; se=(u.var()*np.linalg.inv(X.T@X)[0,0])**.5; print(a,b,f'vs {n}: beta {B[1]:.2f} alpha {25200*B[0]:+.1f} %/yr t {B[0]/se:.1f}',end=' | ')
    print(f'vol {100*e.std()*252**.5:.0f} random {100*r.std()*252**.5:.0f} SPY {100*s.std()*252**.5:.0f}')
