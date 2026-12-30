"""Protocol 13: nine ways to leave the same purchases; the money goes to SPY afterwards."""
import numpy as np,pandas as pd,turn_rounds as t,slow_rounds as s
from entry_rounds import D,wk,rows,near,have,at,Q,EP,C,spy,T,tt,off,H,allr
F=pd.DataFrame(H).ffill(limit=10); wr=t.rsi(F.values[allr]); wsig=wr[at]; m200=F.rolling(200,min_periods=150).mean().values[off:]; good=np.full((len(wk),D.N),True)
for q,w in enumerate(wk): r=np.arange(D.start[w],D.start[w+1]); good[q,D.i[r]]=(pd.Series(Q[r]).rank(pct=True).values>=.5)&(EP[r]>0)|~np.isfinite(EP[r])
NAMES=['hold','sell at +50%','half at +100%','stop -25%','trailing 25%','trailing 40%','weekly RSI over 70','below 200-day','business broken']
def first(c): f=np.flatnonzero(c); return f[0] if len(f) else None
out=[]; recent=np.full(D.N,-99); cost=np.full(D.N,.0015)
for q,w in enumerate(wk):
    r=np.arange(D.start[w],D.start[w+1]); i=D.i[r]; E=(pd.Series(Q[r]).rank(pct=True).values>.7)&(EP[r]>0); cost[i]=D.cost[r]; n=near[at[q]]; fresh=n&(q-recent>26)&have[at[q]]; recent[n]=q
    if q<26: continue
    for j in i[E&fresh[i]]:
        a=rows[q]+1
        for h in(504,756):
            if a+h>=T: continue
            p=C[a:a+h+1,j]/C[a,j]; top=np.maximum.accumulate(p); mk=spy[a:a+h+1]/spy[a]; L=s.LAST[j]-a; b=m200[a:a+h+1,j]; above=C[a:a+h+1,j]>b; was=np.maximum.accumulate(above); wq=np.arange(q+1,len(wk)); wq=wq[rows[wq]<a+h]
            W=lambda c:(lambda f:None if f is None else rows[wq[f]]-a)(first(c)); X=[None,first(p>=1.5),first(p>=2),first(p<=.75),first(p<=.75*top),first(p<=.6*top),W(wsig[wq,j]>70),first(was&~above),W(~good[wq,j])]; row=dict(day=s.d[rows[q]],sym=s.P['syms'][j],h=h,spy=mk[-1])
            for k,x in zip(NAMES,X):
                e=h if x is None else min(x+1,h); share=.5 if k=='half at +100%' and x is not None else 1.
                def leave(e): dead=L<e and L<T-a-6; z=min(e,max(L,0)); v=p[z]*(1-s.hair[j] if dead else 1); return v*(1-cost[j])*((1-cost[j]) if e<h or dead else 1)*mk[-1]/mk[z if dead else e]
                row[k]=share*leave(e)+(1-share)*leave(h); row['days '+k]=min(e,L) if share==1 else h
            out.append(row)
f=pd.DataFrame(out)
if __name__=='__main__':
    for h,lag in((504,24),(756,36)):
        for a in('2022-01-01','2019-12-01'):
            g=f[(f.h==h)&(f.day>=a)]; R={}
            if len(g)<30: continue
            for k in NAMES: x=g[k]; _,z=tt(x-g.hold,g.day,lag) if k!='hold' else (0,0); R[k]=[f'{100*(x.mean()-1):+.1f}',f'{100*(x.median()-1):+.1f}',f'{100*(x-g.spy).mean():+.1f}',f'{100*(x-g.hold).mean():+.1f}',round(z,2),f'{100*(x>g.spy).mean():.0f}%',f'{100*(x<=.7).mean():.1f}%',f'{100*(x>=2).mean():.1f}%',f'{100*(x.quantile(.95)-1):+.0f}',int(g['days '+k].median())]
            print(f'\n{h} days, from {a[:4]}: {len(g)} events, {g.sym.nunique()} stocks, SPY {100*(g.spy.mean()-1):+.1f}%\n'+pd.DataFrame(R,index=['mean %','median','-SPY','-hold','t vs hold','beat SPY','lost 30%+','doubled','best 5%','median days']).T.to_string())
    g=f[(f.h==504)&(f.day>='2022-01-01')]; o=g.hold.sort_values(ascending=False); print('\nwithout the best 10 purchases, hold %+.1f%% against SPY %+.1f%%; best'%(100*(o.iloc[10:].mean()-1),100*(g.spy.mean()-1)),g.loc[o.index[:10],['sym','day','hold']].round(1).values.tolist()); print(f[(f.sym=='NVDA')][['day','h','spy']+NAMES].round(2).to_string())
