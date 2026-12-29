"""All stages are open now. Which similar-market version fits the bot's own mechanics, and what does dynamic exposure do?"""
from rounds import *; import rounds_dynamic as rd, sys
D=Data(20); Dx=Data(20,True,True); state=rd.market_state(D); bot=Bot(D); ALL=lambda w:np.arange(D.start[w],D.start[w+1]); YR=range(1999,2027)
def predict(cols,near=0.25,signed=False):
    d=Dx; X=d.X[:,cols]; keep=d.X; d.X=X; XX,Xy,n=rd.moments(d); d.X=keep; p=np.full(len(D.w),np.nan,np.float32)
    for w in range(D.W):
        if D.year[w]<1999 or D.start[w]==D.start[w+1]: continue
        z=np.flatnonzero((D.rows+20<=D.rows[w])&(n>100)&np.isfinite(state).all(1)); q=((state[z]-state[w])**2).sum(1); near_=z[np.argsort(q,kind='stable')[:max(48,int(near*len(z)))]]; om=np.zeros(D.W); om[near_]=1
        p[D.start[w]:D.start[w+1]]=X[D.start[w]:D.start[w+1]]@rd.solve(XX,Xy,n,om,signed)
    return p
def yearly(p,keep=None,**k): return np.array([100*(bot.run((lambda w:top(D,p,w)) if p is not None else ALL,f'{Y}-01-01',f'{Y}-12-31',n=100 if p is not None else 300,keep=(lambda w:top(D,p,w,keep)) if keep else None,**k)[:,-1].mean()/1e4-1) for Y in YR])
Y=np.array(YR); names=Dx.names; full=list(range(len(names))); noseason=[k for k in full if names[k]!='season']; old=[k for k in full if names[k] not in ('season','day_mom','day_rev')]
rnd=yearly(None); st=lambda x:[round(x[(Y>=a)&(Y<=b)].mean(),1) for a,b in STAGES.values()]
def line(n,x): d=x-rnd; q=Y>=2006; print(f'{n:44s} bot %/yr {st(x)} | minus random {st(d)} | all {d.mean():+.1f} t {d.mean()/d.std(ddof=1)*len(d)**.5:.1f} wins {(d>0).sum()}/28 | since 2006 {d[q].mean():+.1f} t {d[q].mean()/d[q].std(ddof=1)*q.sum()**.5:.1f} wins {(d[q]>0).sum()}/21',flush=True)
print('random',st(rnd))
P={}
for n,c,s in (('RU all 14 signals',full,False),('RU without season',noseason,False),('RU the 11 first signals',old,False),('R (story) all 14',full,True),('R (story) without season',noseason,True)): P[n]=predict(c,signed=s); line(n,yearly(P[n]))
Z=dict(np.load('../data/rounds_pred20nx.npz'))
for m in ('L1','L3','L10','S','A','W26','W156','N3'): line(m+'@20nx',yearly(Z[m]))
np.savez('../data/live_candidates.npz',**{k.replace(' ','_'):v for k,v in P.items()})
