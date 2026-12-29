"""Is the similar-market strategy a fluke of one setting? Stages 1-3 only."""
from rounds import *; import rounds_dynamic as rd
D=Data(20,True,True); XX,Xy,n=rd.moments(D); state=rd.market_state(D); yr=D.year; base=cohorts(D,lambda w:np.arange(D.start[w],D.start[w+1]),False)
def run(near=0.25,cols=(0,1,2),far=False,rand=False,signed=False,seed=0):
    p=np.full(len(D.w),np.nan,np.float32); g=np.random.default_rng(seed)
    for w in range(D.W):
        if yr[w]>2019 or D.start[w]==D.start[w+1]: continue
        k=np.flatnonzero((D.rows+20<=D.rows[w])&(n>100)&np.isfinite(state).all(1))
        if len(k)<104 or not np.isfinite(state[w]).all(): continue
        d=((state[k][:,cols]-state[w][list(cols)])**2).sum(1); d=g.random(len(k)) if rand else (-d if far else d); z=k[np.argsort(d,kind='stable')[:max(48,int(near*len(k)))]]
        om=np.zeros(D.W); om[z]=1; p[D.start[w]:D.start[w+1]]=D.X[D.start[w]:D.start[w+1]]@rd.solve(XX,Xy,n,om,signed)
    e=buffered(D,p)[0]-base; q=lambda a,b:(yr>=a)&(yr<=b); return [round(nw(e[q(1999,2019)]),2)]+[round(5200*np.nanmean(e[q(*STAGES[s])]),1) for s in (1,2,3)]
print('t 1999-2019, then excess %/yr in stages 1,2,3')
for v in (0.10,0.15,0.25,0.35,0.5,1.0): print('nearest',v,run(v))
for c,l in (((0,),'trend only'),((1,),'volatility only'),((2,),'spread only'),((0,1),'trend+vol'),((1,2),'vol+spread'),((0,2),'trend+spread')): print(l,run(cols=c))
print('the least similar quarter instead',run(far=True)); print('a random quarter of the past',*[run(rand=True,seed=s) for s in range(3)])
