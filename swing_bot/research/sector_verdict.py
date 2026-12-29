"""The locked versions over stages 2 and 3, and how all versions did since 2010"""
import numpy as np,pandas as pd,sector_rounds as S
from rounds import nw
LOCK={'sectors':('REVT','REVT'),'assets':('MA','REVT'),'industries':('REVT','LVT')}; A=[];rows=[]; D=S.DATES
def alpha(r,a,b):
    q=(D>=a)&(D<=b); f=np.nan_to_num(S.RF[q]); w=np.arange(q.sum())//5; W=lambda x:pd.Series(np.log1p(x)).groupby(w).sum().values; x,z=W(r[q])-W(f),W(S.SPY[q])-W(f); return x-np.cov(x,z)[0,1]/z.var(ddof=1)*z
al=[]
for n,(p,q) in LOCK.items():
    g=S.Group(n); a=np.r_[alpha(g.R[p],*S.STAGES[2]),alpha(g.R[q],*S.STAGES[3])]; al.append(a); print(n,'locked, stages 2-3: alpha %.1f%%/yr t %.2f'%(5200*a.mean(),nw(a,8)))
    for k,v in g.R.items(): s=S.stat(v,'2010-01-01','2026-12-31'); rows.append((n,k,s['CAGR'],s['maxDD'],s['sharpe'],s['alpha'],s['t']))
m=np.mean(al,0); print('all three together: alpha %.1f%%/yr t %.2f'%(5200*m.mean(),nw(m,8))); t=pd.DataFrame(rows,columns=['group','v','CAGR','maxDD','sharpe','alpha','t']); s=S.stat(S.SPY,'2010-01-01','2026-12-31'); print('SPY since 2010 CAGR %.1f DD %.0f sharpe %.2f'%(s['CAGR'],s['maxDD'],s['sharpe'])); print('versions',len(t),'higher return than SPY',int((t.CAGR>s['CAGR']).sum()),'higher sharpe',int((t.sharpe>s['sharpe']).sum()),'positive alpha',int((t.alpha>0).sum()),'t above 2',int((t.t>2).sum())); print(t.sort_values('CAGR',ascending=False).head(6).round(2).to_string(index=False)); print(t.sort_values('sharpe',ascending=False).head(6).round(2).to_string(index=False))
