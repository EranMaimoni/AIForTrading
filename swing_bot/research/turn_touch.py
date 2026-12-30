"""After the verdict, exploratory: the touch of the 200-week average may come up to 4 or 8 weeks before the oscillator turns."""
import numpy as np,pandas as pd,turn_rounds as t,slow_rounds as s
from rounds import nw
D=s.D; H,off=t.history(); wk=s.wk; rows=D.rows[wk]; allr=np.unique(np.r_[t.weekly_rows(s.d[:rows[0]])[:-1]+off,rows+off]); near,turn,_=t.signals(H,None,allr); at=np.searchsorted(allr,rows+off); Q,EP=s.Z['quality'],s.Z['ep']; avg=s.base(); cost=np.full(D.N,.0015); nv=list(s.P['syms']).index('NVDA')
for back in(1,4,8):
    nb=pd.DataFrame(near).rolling(back,min_periods=1).max().values>0; ev=[]; hit=[]
    for q,w in enumerate(wk):
        r=np.arange(D.start[w],D.start[w+1]); i=D.i[r]; E=(pd.Series(Q[r]).rank(pct=True).values>.7)&(EP[r]>0); e=i[E&nb[at[q],i]&turn['weekly 30'][at[q],i]]; ev.append(e); cost[i]=D.cost[r]
        if nv in e: hit.append(str(D.week_date[w].date()))
    x,size=t.port(ev,rows,26,s.RET,s.LAST,s.hair,cost); y=np.where(np.isnan(x),s.SPY,x); e=t.ex(x,avg,s.d,s.A0,s.B0); f=t.ex(x,s.SPY,s.d,s.A0,s.B0)
    print(f'touch within {back} weeks: buys {sum(map(len,ev))}','%.1f/%.0f'%s.perf(y,s.A0,s.B0),'-avg %+.1f t %.2f | -SPY %+.1f t %.2f'%(5200*e.mean(),nw(e),5200*f.mean(),nw(f)),'by stage vs SPY',[f'{5200*t.ex(x,s.SPY,s.d,*s.ST[k]).mean():+.1f}' for k in s.ST],'NVDA bought',hit)
