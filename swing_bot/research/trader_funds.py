"""Protocols 21 and 22: index, sector and crypto funds in the trader; one medium slot is kept for the best of them."""
import os,pickle,dataclasses,numpy as np,pandas as pd,trader_rounds as R
from trader_rounds import T,P,d
from concurrent.futures import ProcessPoolExecutor
F=list(T.FUNDS); N0=len(R.HAIR); ALL=('2019-07-01','2026-12-28')
def part(a):
    G,ts=a; out={}; H={k:v.copy() for k,v in G.items()}
    for k in H: H[k][1:,-2:]=G[k][:-1,-2:]   # the crypto day ends after the New York close: only yesterday's is known
    for t in ts: q=slice(t-T.BARS+1,t+1); f=lambda k:pd.DataFrame(H[k][q],columns=range(N0,N0+len(F))); x=T.measure(f('c'),f('h'),f('l'),f('dv')); x.loc[x.index[-2:],'money']=1e9; out[t]=x.astype({k:'float32' for k in x if x[k].dtype=='float64'})
    return out
def job(a):
    funds,span,seed=a; G,E,X,SP=pickle.load(open('../data/trader_funds.pkl','rb')),*[pickle.load(open(f'../data/{n}.pkl','rb')) for n in('trader_fx','trader_x','trader_spy')]
    for k in('o','h','l','c'): P[k]=np.hstack([P[k][:,:N0],np.nan_to_num(G[k]).astype('float32')])
    P['valid']=np.hstack([P['valid'][:,:N0],np.isfinite(G['c'])]); R.HAIR=np.r_[R.HAIR[:N0],np.zeros(len(F))]; T.FUNDS={k:'' for k in range(N0,N0+len(F))}
    T.FUND_SLOTS=int(funds in('slot','no crypto')); use=slice(None,-2) if funds in('compete','no crypto') else slice(None)
    if funds: X={t:(pd.concat([x,E[t].iloc[use]]).astype({'above200':bool,'traded':bool,'top20':bool,'top60':bool}),c) for t,(x,c) in X.items()}
    for s in T.SLEEVES.values(): s['rules']=dataclasses.replace(s['rules'],commission=2.5)
    e,tr=R.simulate(X,R.Bars(),SP,None,*span,capital=5e4); return a,e,tr
V=('','compete','slot','no crypto')
if __name__=='__main__':
    from bot.prices import fetch
    B={k:fetch({'IBIT':'BTC-USD','ETHA':'ETH-USD'}.get(k,k),'2016-11-01','2026-12-29') for k in F}; g=lambda c:np.column_stack([(B[k][c]*(B[k].factor if c!='dollar_volume' else 1)).reindex(d) for k in F]); G={'o':g('open'),'h':g('high'),'l':g('low'),'c':g('close'),'dv':g('dollar_volume')}; pickle.dump(G,open('../data/trader_funds.pkl','wb'))
    with ProcessPoolExecutor(4) as p:
        E={}; [E.update(x) for x in p.map(part,[(G,t) for t in np.array_split(np.arange(R.t0,len(d)),4)])]; pickle.dump(E,open('../data/trader_fx.pkl','wb'))
        O={(a[0],a[1]):(e,tr) for a,e,tr in p.map(job,[(f,s,0) for s in(R.A0,R.B0,ALL) for f in V])}
    for s in(R.A0,R.B0,ALL):
        q=R.spyline(s); y={f:O[f,s][0].sum(axis=1).values/5e4 for f in V}; print(s[0][:4],'-',s[1][:4],'SPY %.1f/%.0f'%R.stat(q))
        for f in y:
            e,tr=O[f,s]; z=pd.DataFrame(tr); m=z.symbol>=N0; print(f'  {f or "stocks only":12}','%.1f/%.0f against SPY %+.1f t %.2f'%(*R.stat(y[f]),*R.against(y[f],q)),{k:round(R.stat(e[k].values/(5e4*T.SLEEVES[k]['share']))[0],1) for k in e},'trades',len(z),'| funds',int(m.sum()),'mean %+.2f%% stocks (short, medium) %+.2f%%'%(z[m].return_pct.mean() if m.any() else 0,z[~m&(z.book!='long')].return_pct.mean()),z[m].symbol.map(lambda k:F[k-N0]).value_counts().head(17).to_dict() if m.any() else '')
        print('  slot minus compete %+.1f t %.2f | slot minus stocks only %+.1f t %.2f'%(*R.against(y['slot'],y['compete']),*R.against(y['slot'],y[''])))
