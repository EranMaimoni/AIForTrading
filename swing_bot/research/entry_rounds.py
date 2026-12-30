"""Protocol 12: six ways to put the same sum into a quality stock that came down to its 200-week average."""
import numpy as np,pandas as pd,turn_rounds as t,slow_rounds as s
D=s.D; H,off=t.history(); wk=s.wk; rows=D.rows[wk]; allr=np.unique(np.r_[t.weekly_rows(s.d[:rows[0]])[:-1]+off,rows+off]); near,turn,have=t.signals(H,None,allr); at=np.searchsorted(allr,rows+off); Q,EP=s.Z['quality'],s.Z['ep']; C=s.C.values; spy=pd.Series(D.spy).ffill().values; T=len(C)
dr=t.rsi(pd.DataFrame(H).ffill(limit=10).values)[off:]; NV=list(s.P['syms']).index('NVDA')
def value(j,buys,start,end):
    """buys = [(row, share)]; the rest waits in SPY; a dead stock is worth its last price less the haircut, then waits in SPY"""
    v=0.; left=1.; L=s.LAST[j]
    for b,x in buys:
        if b>=end or b>L: continue
        left-=x; q=x*spy[b]/spy[start]*(1-COST[j]); e=min(end,L); q*=C[e,j]/C[b,j]
        if L<end and L<T-6: q*=(1-s.hair[j])*spy[end]/spy[L]
        v+=q
    return v+left*spy[end]/spy[start]
NAMES=['all at once','monthly DCA','weekly DCA','ladder -10/-20','wait daily RSI','wait weekly RSI']; COST=np.full(D.N,.0015); out=[]; recent=np.full(D.N,-99)
for q,w in enumerate(wk):
    r=np.arange(D.start[w],D.start[w+1]); i=D.i[r]; E=(pd.Series(Q[r]).rank(pct=True).values>.7)&(EP[r]>0); COST[i]=D.cost[r]; n=near[at[q]]; fresh=n&(q-recent>26)&have[at[q]]; recent[n]=q
    if q<26: continue                      # the first half year only teaches which touches are new
    for j in i[E&fresh[i]]:
        a=rows[q]+1
        if a+252>=T: out.append(dict(day=s.d[rows[q]],sym=s.P['syms'][j],h=0)); continue
        lad=[(a,1/3)]
        for z,k in((.9,1/3),(.8,1/3)):
            f=np.flatnonzero(C[a:a+252,j]<=z*C[a,j]); lad+=[(a+f[0]+1,k)] if len(f) else []
        x=dr[a-1:a+126,j]; f=np.flatnonzero((x[1:]>=30)&(x[:-1]<30)); f2=np.flatnonzero(turn['weekly 30'][at[q]:at[min(q+26,len(wk)-1)]+1,j])
        B=[[(a,1.)],[(a+21*k,1/6) for k in range(6)],[(a+5*k,1/6) for k in range(6)],lad,[(a+f[0]+1,1.)] if len(f) else [],[(rows[min(q+f2[0],len(wk)-1)]+1,1.)] if len(f2) else []]
        for h in(252,504):
            if a+h<T: m=spy[a+h]/spy[a]; out.append(dict(day=s.d[rows[q]],sym=s.P['syms'][j],h=h,spy=m,deep=C[a:a+253,j].min()/C[a,j]-1,**{k:value(j,b,a,a+h) for k,b in zip(NAMES,B)},**{'in '+k:sum(u for y,u in b if y<a+h) for k,b in zip(NAMES,B)}))
f=pd.DataFrame(out)
def tt(x,day,lag):
    m=x.groupby(day.dt.to_period('M')).mean(); m=m.reindex(pd.period_range(m.index[0],m.index[-1],freq='M')).dropna(); e=(m-m.mean()).values; v=(e@e+2*sum((1-k/(lag+1))*(e[k:]@e[:-k]) for k in range(1,min(lag,len(e)-1)+1)))/len(e)**2; return m.mean(),m.mean()/v**.5
if __name__=='__main__':
    for h,lag in((252,12),(504,24)):
        for a,b in(('2019-12-01','2021-12-31'),('2022-01-01','2026-12-31'),('2019-12-01','2026-12-31')):
            g=f[(f.h==h)&(f.day>=a)&(f.day<=b)]
            if len(g)<30: continue
            R={}
            for k in NAMES:
                x=g[k]-g.spy; m,t1=tt(x,g.day,lag); m2,t2=tt(g[k]-g['all at once'],g.day,lag) if k!=NAMES[0] else (0,0); R[k]=[f'{100*(g[k].mean()-1):+.1f}',f'{100*x.mean():+.1f}',f'{100*x.median():+.1f}',f'{100*m:+.1f}',round(t1,2),round(t2,2),f'{100*(x>0).mean():.0f}%',f'{100*(g[k]<=.7).mean():.1f}%',f'{100*g[k].quantile(.05)-100:+.0f}',f"{100*g['in '+k].mean():.0f}%"]
            print(f'\n{h} days after, {a[:4]}-{b[:4]}: {len(g)} events, {g.sym.nunique()} stocks, SPY {100*(g.spy.mean()-1):+.1f}%, fell 20%+ more within a year: {100*(g.deep<=-.2).mean():.0f}%\n'+pd.DataFrame(R,index=['mean %','-SPY mean','-SPY median','-SPY monthly','t','t vs at once','beat SPY','lost 30%+','worst 5%','share invested']).T.to_string())
    print('\nopen events, last 3 months',sorted({(str(x.day.date()),x.sym) for x in f[(f.h==0)&(f.day>='2026-10-01')].itertuples()})[-40:]); print('NVDA',f[f.sym=='NVDA'].round(2).to_string())
