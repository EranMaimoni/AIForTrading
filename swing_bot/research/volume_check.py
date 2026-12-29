"""Descriptive: unusual volume with a rising price - how often, and what came after? 1000 most traded stocks, 2019-2026."""
import numpy as np,pandas as pd,slow_rounds as s
D=s.D; dv=pd.DataFrame(np.where(s.V,s.P['dv'],np.nan)); hot=(dv.rolling(10,min_periods=8).mean()/dv.shift(10).rolling(120,min_periods=80).median()).values
C=s.C; ma=(C/C.rolling(50,min_periods=40).mean()).values; Cv=C.values; spy=pd.Series(D.spy).ffill().values; T=len(s.d); out=[]
for w in s.wk[::4]:
    t=D.rows[w]; i=D.i[D.start[w]:D.start[w+1]]; r10=Cv[t,i]/Cv[t-10,i]-spy[t]/spy[t-10]; f=pd.DataFrame({'w':w,'hot':hot[t,i],'ma':ma[t,i],'r10':r10})
    for h in(21,126):
        if t+h<T: m=Cv[t+h,i]/Cv[t,i]*np.where(s.LAST[i]<t+h-5,1-s.hair[i],1); f[f'x{h}']=m-spy[t+h]/spy[t]; f[f'a{h}']=f[f'x{h}']-np.nanmean(f[f'x{h}'])
    out.append(f)
f=pd.concat(out); S={'all':f.hot>-1,'volume 1.5x + above 50d + beating SPY':(f.hot>=1.5)&(f.ma>1)&(f.r10>0),'same, rise under 25%':(f.hot>=1.5)&(f.ma>1)&(f.r10>0)&(f.r10<.25),'volume 1.5x, falling':(f.hot>=1.5)&(f.r10<0),'volume 2.5x, rising':(f.hot>=2.5)&(f.ma>1)&(f.r10>0)}
for k,g in S.items():
    h=f[g]; line='%-40s %4.1f%% of rows'%(k,100*g.mean())
    for n in(21,126): m=h.groupby('w')[f'a{n}'].mean().dropna(); lag=max(1,round(n/20)); e=(m-m.mean()).values; v=(e@e+2*sum((1-j/(lag+1))*(e[j:]@e[:-j]) for j in range(1,lag+1)))/len(e)**2; line+=f' | {n}d vs average stock {100*m.mean():+.1f}% t {m.mean()/max(v,1e-12)**.5:.1f}, vs SPY {100*h[f"x{n}"].mean():+.1f}%, big winners(+50%) {100*(h[f"x{n}"]>.5).mean():.1f}%'
    print(line)
