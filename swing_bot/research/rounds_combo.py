"""similar-market picks and market-trend exposure inside the bot's mechanics; each stage is one continuous run from $10,000"""
from rounds import *
D=Data(20); bot=Bot(D); ALL=lambda w:np.arange(D.start[w],D.start[w+1]); P=dict(np.load('../data/live_candidates.npz')); q=pd.Series(D.spy); up=(q>q.rolling(200).mean()).values[D.rows]; NONE=np.zeros(0,int)
def cagr(e,n): return 100*((e[:,-1]/1e4)**(252/n)-1)
def dd(e): return 100*(e/np.maximum.accumulate(np.maximum(e,1e4),axis=1)-1).min(1)
def run(p,filt,**k):
    f=ALL if p is None else (lambda w:top(D,p,w)); el=(lambda w:f(w) if up[w] else NONE) if filt else f
    kp=(lambda w:ALL(w) if up[w] else NONE) if filt=='exit' else None
    out=[]
    for a,b in STAGES.values():
        e=bot.run(el,f'{a}-01-01',f'{b}-12-31',n=100,keep=kp,**k); out.append((np.median(cagr(e,e.shape[1])),np.median(dd(e))))
    return out
def show(n,o): print(f'{n:58s}',' | '.join(f'{c:5.1f}/{d:4.0f}' for c,d in o),f' | mean {np.mean([c for c,_ in o]):.1f}',flush=True)
s=pd.Series(D.spy,D.dates); o=[]
for a,b in STAGES.values(): x=s[(s.index.year>=a)&(s.index.year<=b)]; x=x/s[s.index.year<a].iloc[-1]; o.append((100*(x.iloc[-1]**(252/len(x))-1),100*(x/x.cummax().clip(lower=1)-1).min()))
print('median book, CAGR/max drawdown per stage'); show('SPY',o)
R,RU=P['R_(story)_all_14'],P['RU_all_14_signals']
for n,p in (('random',None),('R',R),('RU',RU)):
    show(n,run(p,False)); show(n+' + no new buys below the 200-day average',run(p,'no buys')); show(n+' + sell all below the 200-day average',run(p,'exit'))
# keep=... switches the 60-session limit off, so show the same without the limit
show('R without the 60-session limit',run(R,False,maxd=10**6)); show('random without the 60-session limit',run(None,False,maxd=10**6))
