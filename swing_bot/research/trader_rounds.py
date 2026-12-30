"""Protocol 20: the simulation runs the functions of bot/trader.py day by day.  python trader_rounds.py prep | run"""
import sys,pickle,numpy as np,pandas as pd
sys.path.insert(0,'/home/user/AIForTrading/swing_bot')
from concurrent.futures import ProcessPoolExecutor
from bot import trader as T
P=dict(np.load('../data/panel_info.npz',allow_pickle=True)); T.MIN_PRICE=0.   # the weekly table already asks for 5 dollars, in the price of that day
d=pd.DatetimeIndex(P['dates']); I=np.load('../data/info.npz',allow_pickle=True); W,WI,ROWS=I['w'],I['i'],I['rows']; start=np.searchsorted(W,np.arange(len(ROWS)+1)); A=np.load('../data/slow.npz')['A']; HAIR=P['hair']; t0=d.searchsorted(pd.Timestamp('2019-06-20')); full=np.flatnonzero(np.diff(start)>=900); wrow=ROWS[full]
def prep_part(ts):
    V=P['valid']; g={k:np.where(V,P[k],np.nan) for k in('c','h','l')}; g['dv']=np.where(V,P['dv'],np.nan); out={}
    for t in ts:
        w=full[np.searchsorted(wrow,t,side='right')-1]; i=WI[start[w]:start[w+1]]; q=slice(t-T.BARS+1,t+1); f=lambda k:pd.DataFrame(g[k][q][:,i],columns=i); x=T.measure(f('c'),f('h'),f('l'),f('dv')); x['raw']=P['raw'][t][i]; week=t in set(wrow); out[t]=(x.astype({k:'float32' for k in x if x[k].dtype=='float64'}),pd.Series(A[start[w]:start[w+1]],index=i) if week else None)
    return out
class Bars:
    def __init__(s): s.f={k:P[k] for k in('o','h','l','c')}; s.V=P['valid']
    def day(s,t):
        def bar(k): return {'open':float(s.f['o'][t,k]),'high':float(s.f['h'][t,k]),'low':float(s.f['l'][t,k]),'close':float(s.f['c'][t,k]),'split':1.,'dividend':0.} if s.V[t,k] else None
        return bar
class Sim(T.Sleeve):
    def _close(s,p,session,price,reason,closed): super()._close(p,session,price*(1-float(HAIR[p.symbol])) if reason=='delisted' else price,reason,closed)
def spy_moves():
    from bot.prices import fetch
    b=fetch('SPY','2018-12-01','2026-12-29'); a=b[['open','close']].mul(b.factor,axis=0).reindex(d); return (a.open/a.close.shift()).values,(a.close/a.open).values
def simulate(X,bars,sp,picks,a,b,choice=T.choose,capital=1e4,only=None,detail=False):
    names=[only] if only else list(T.SLEEVES); books={k:Sim(k,capital*T.SLEEVES[k]['share'],T.SLEEVES[k]['rules']) for k in names}; i0,i1=d.searchsorted(pd.Timestamp(a)),d.searchsorted(pd.Timestamp(b),side='right'); eq=[]; tr=[]; first=True
    for t in range(i0-1,i1):
        if t>=i0:
            bar=bars.day(t); day=str(d[t].date())
            for k in names: tr+=books[k].session(day,bar,{'overnight':sp[0][t],'intraday':sp[1][t]})
            eq.append([books[k].equity for k in names])
        if t+1<i1:
            x,co=X[t]; weekly=co is not None or first
            if first and co is None: co=next((X[u][1] for u in range(t,t-8,-1) if u in X and X[u][1] is not None),None)
            T.decide(books,x,co,str(d[t+1].date()),set(names) if weekly else {'short'}&set(names),choice=choice,picks=picks); first=False
    e=np.array(eq); return (pd.DataFrame(e,index=d[i0:i1],columns=names),tr)
def stat(e): e=np.r_[1,e]; return 100*(e[-1]**(252/(len(e)-1))-1),100*(e/np.maximum.accumulate(e)-1).min()
def against(e,s):
    from rounds import nw
    g=np.arange(len(e))//5; x=pd.Series(np.diff(np.log(np.r_[1,e]))-np.diff(np.log(np.r_[1,s]))).groupby(g).sum().values; return 5200*x.mean(),nw(x)
A0,B0=('2019-07-01','2022-12-31'),('2023-01-01','2026-12-28')
def one(arg):
    global X,BR,SP
    if 'X' not in globals(): X=pickle.load(open('../data/trader_x.pkl','rb')); BR=Bars(); SP=pickle.load(open('../data/trader_spy.pkl','rb'))
    picks,span,only,cap,seed=arg; choice=T.choose
    if seed is not None:
        rng=np.random.default_rng(seed)
        def choice(name,x,company): return pd.Series(np.sort(rng.random(len(x)))[::-1],index=rng.permutation(x.index)) if name[0]!='L' else pd.Series(1.,index=rng.permutation(x.index))
    return simulate(X,BR,SP,picks,*span,choice=choice,only=only,capital=cap)
def spyline(span): SP=pickle.load(open('../data/trader_spy.pkl','rb')); m=(d>=span[0])&(d<=span[1]); return np.cumprod(SP[0][m]*SP[1][m])
if __name__=='__main__':
    if sys.argv[1]=='prep':
        ts=np.array_split(np.arange(t0,len(d)),4); 
        with ProcessPoolExecutor(4) as p: R=list(p.map(prep_part,ts))
        pickle.dump({k:v for r in R for k,v in r.items()},open('../data/trader_x.pkl','wb')); pickle.dump(spy_moves(),open('../data/trader_spy.pkl','wb')); print('days',sum(map(len,R)))
    if sys.argv[1]=='run':
        V={'short':['S1','S2','S3'],'medium':['M1','M2','M3'],'long':['L1','L2','L3']}; jobs=[({s:v},A0,s,1e4,None) for s in V for v in V[s]]; sa,sb=spyline(A0),spyline(B0)
        with ProcessPoolExecutor(4) as p:
            R=list(p.map(one,jobs)); best={}; print('SPY build %.1f/%.0f locked %.1f/%.0f'%(*stat(sa),*stat(sb)))
            for (pk,_,s,_,_),(e,tr) in zip(jobs,R):
                y=e[s].values/(1e4*T.SLEEVES[s]['share']); g=against(y,sa); r=[q['return_pct'] for q in tr]; print(s,pk[s],'build %.1f/%.0f against SPY %+.1f t %.2f | trades %d avg %+.2f%% win %.0f%%'%(*stat(y),*g,len(tr),np.mean(r),100*np.mean(np.array(r)>0))); best[s]=max(best.get(s,(-9,'')),(g[1],pk[s]))
            pick={s:v[1] for s,v in best.items()}; print('CHOSEN',pick)
            more=[(pick,A0,None,1e4,None),(pick,B0,None,1e4,None),(pick,B0,None,1e5,None),*[(pick,B0,None,1e4,k) for k in range(60)]]; Q=list(p.map(one,more,chunksize=2))
        for n,(e,tr),s,cap in(('build',Q[0],sa,1e4),('LOCKED',Q[1],sb,1e4),('LOCKED, 100k account',Q[2],sb,1e5)):
            y=e.sum(axis=1).values/cap; print(n,'%.1f/%.0f against SPY %+.1f t %.2f'%(*stat(y),*against(y,s)),'| trades',len(tr),{int(k):round(100*(v[1]/v[0]-1),1) for k,v in {yr:(np.r_[1,y][np.flatnonzero(e.index.year==yr)[0]],y[np.flatnonzero(e.index.year==yr)[-1]]) for yr in sorted(set(e.index.year))}.items()})
            for k in e: 
                z=e[k].values/(cap*T.SLEEVES[k]['share']); q=[u for u in tr if u['book']==k]; print('   ',k,'%.1f/%.0f against SPY %+.1f t %.2f'%(*stat(z),*against(z,s)),'trades',len(q),'avg %+.2f%% win %.0f%% days held %.0f'%(np.mean([u['return_pct'] for u in q]),100*np.mean([u['return_pct']>0 for u in q]),np.mean([u['sessions'] for u in q])),pd.Series([u['reason'] for u in q]).value_counts().to_dict())
        rnd=np.array([stat(e.sum(axis=1).values/1e4)[0] for e,_ in Q[3:]]); me=stat(Q[1][0].sum(axis=1).values/1e4)[0]; print('random picks, same exits, locked: median %.1f (5-95%%: %.1f to %.1f); ours beats %.0f%%'%(np.median(rnd),*np.percentile(rnd,[5,95]),100*np.mean(me>rnd)))
