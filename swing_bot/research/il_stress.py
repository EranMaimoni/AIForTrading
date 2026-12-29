"""After the verdict of protocol 7: where does the result of W12x5 on Israeli funds come from? Exploratory."""
import re,numpy as np,pandas as pd,world_rounds as w
from rounds import nw
D,N=pd.read_pickle('../data/il.pkl'); fx=pd.read_pickle('../data/country.pkl')['ILS=X'].dropna(); fx=fx.drop(pd.Timestamp('2011-03-01'),errors='ignore')
days=w.DATES[w.DATES>='2003-12-02']; F=fx.reindex(fx.index.union(days)).ffill().reindex(days); us=pd.DataFrame({'SPX':w.SPX,'NDX':w.r.Nasdaq.values},w.DATES).reindex(days); L=lambda s:D[s].reindex(D[s].index.union(days)).ffill().reindex(days)
usd=(1+us).cumprod(); P=pd.DataFrame({'TA35':L('TA35.TA'),'TA90':L('TA90.TA'),'SPX':usd.SPX*F,'NDX':usd.NDX*F}); TA=L('^TA125.TA'); R=P.pct_change(fill_method=None).fillna(0); S=R.SPX.values; NN=len(days)
def perf(x,a,b): x=x[(days>=a)&(days<=b)]; e=np.cumprod(1+x); return 100*(e[-1]**(252/len(x))-1),100*(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min()
def diff(x,a,b,y=S): q=(days>=a)&(days<=b); g=np.arange(q.sum())//5; return pd.Series(np.log1p(x[q])-np.log1p(y[q])).groupby(g).sum().values
def hold(a,at,r,k,cost=.001):
    s=pd.DataFrame(a).rolling(k,min_periods=1).mean().values; H=np.zeros((NN,r.shape[1]))
    for i,t in enumerate(at): H[t+2:(at[i+1]+2 if i+1<len(at) else None)]=s[i]
    return (H*r).sum(1)-np.abs(np.diff(H,axis=0,prepend=np.zeros((1,r.shape[1])))).sum(1)*cost,H
dec=np.flatnonzero(w.decision_mask(days)); dec=dec[dec>=253]; A,B='2021-01-08','2026-12-31'; ta=TA.pct_change(fill_method=None).fillna(0).values
skip=re.compile(r'bond|gov|treasury|CPI|makam|corporate|iboxx|deposit|money|shekel|fixed|T-?bill|credit|note|short|leverag|\*[23]|long|brent|silver|gold|crude',re.I); bad={'HRL-F77.TA','HRL-F216.TA','HRL-F217.TA','MTF-F95.TA','MTF-F103.TA','MTF-F104.TA'}; c=[s for s in D if '-F' in s or '-S' in s]; c=[s for s in c if not skip.search(N[s][0]) and s not in bad]; X=pd.DataFrame({s:L(s) for s in c}); real=pd.DataFrame({s:D[s].reindex(days).notna() for s in c}); r=X.pct_change(fill_method=None); have=(X.shift(252).notna()&(real.rolling(63).sum()>=30)).values; r0=r.fillna(0).values; wk=(1+r.fillna(0)).rolling(5).apply(np.prod,raw=True)-1
per=days[dec].to_period('M'); mon=dec[np.r_[per[1:]!=per[:-1],True]]; mon=mon[days[mon]>='2020-12-25']; print('funds',len(c),'eligible',int(have[mon[0]].sum()),int(have[mon[-1]].sum()))
def pick(t,a,k,sign=1):
    v=np.where(have[t],sign*(X.values[t]/X.values[t-a]-1),np.nan); q=wk.values[t-250:t+1:5]; g=np.flatnonzero(np.isfinite(v)); g=g[np.argsort(-v[g],kind='stable')]; C=np.corrcoef(q[:,g].T); o=[]
    for i in range(len(g)):
        if all(not C[i,j]>.97 for j in o): o.append(i)
        if len(o)==k: break
    z=np.zeros(len(c)); z[g[o]]=1/len(o); return z
E={k:hold(np.array([pick(t,*a) for t in mon]),mon,r0,3) for k,a in {'W12x5 (locked)':(252,5),'W12x1':(252,1),'W12x20':(252,20),'W6x5':(126,5),'C12x5':(252,5,-1)}.items()}; E['EQ']=hold(np.array([have[t]/have[t].sum() for t in mon]),mon,r0,3)
def show(n,x): z=diff(x,A,B); y={q:round(100*(np.prod(1+x[(days.year==q)&(days>=A)])-np.prod(1+S[(days.year==q)&(days>=A)]))) for q in range(2021,2027)}; print('%-34s %.1f/%.0f minus S&P %.1f t %.2f'%(n,*perf(x,A,B),5200*z.mean(),nw(z,8)),y)
x,H=E['W12x5 (locked)']; show('W12x5',x); q=(days>=A); con=pd.Series((H*r0)[q].sum(0),index=[N[s][0][-52:]+' '+s for s in c]).sort_values(ascending=False); print('contribution, points:',(100*con[:12]).round(0).to_dict())
v=days.year!=2025; k=q&v; print('without 2025: W12x5 %.1f S&P %.1f a year'%tuple(100*(np.prod(1+z[k])**(252/k.sum())-1) for z in(x,S)))
def beta(s): y=wk[s].values[q][::5]; f=pd.DataFrame(np.column_stack([S,ta])).rolling(5).sum().values[q][::5]; g=np.isfinite(y)&(y!=0); return np.linalg.lstsq(np.column_stack([np.ones(g.sum()),f[g]]),y[g],rcond=None)[0][1:].round(1)
gen=[s for s in c if (H[q][:,c.index(s)]>0).any()]; print('picked funds, beta to S&P and TA-125, weekly volatility a year:'); 
for s in gen:
    z=wk[s].values[q][::5]; z=z[np.isfinite(z)]; vv=z.std()*52**.5
    if vv>.32 or beta(s).sum()>1.6: print('  ',s,N[s][0][-50:],beta(s),'%.0f%%'%(100*vv),str(D[s].index[0])[:10])
def again(drop):
    global have
    keep=have.copy(); have=have.copy(); have[:,[i for i,s in enumerate(c) if s in drop]]=False; z=hold(np.array([pick(t,252,5) for t in mon]),mon,r0,3)[0]; have=keep; return z
ins=[s for s in c if re.search(r'bank|insur|financ',N[s][0],re.I) and re.search(r'TA|Tel Aviv|Israel|Insurance|Banks',N[s][0]) and 'S&P' not in N[s][0] and 'STOXX' not in N[s][0]]; print(ins); show('without Israeli banks and insurance',again(ins))
gm=[s for s in c if re.search(r'stock market|^\S+ .*Limited$|Ltd\.?$',N[s][0],re.I)]; show('without funds with no clear name',again(gm)); hv=[s for s in gen if beta(s).sum()>1.6]; print('likely leveraged',hv); show('without likely leveraged',again(hv))
f=pd.DataFrame(np.column_stack([S,ta,R.NDX.values])).rolling(5).sum().values[q][::5]; y=pd.Series(x).rolling(5).sum().values[q][::5]; X_=np.column_stack([np.ones(len(y)),f]); co=np.linalg.lstsq(X_,y,rcond=None)[0]; e=y-X_@co; print('against S&P, TA-125, Nasdaq: alpha %.1f%% t %.2f betas'%(5040*co[0],nw(co[0]+e,8)),co[1:].round(2)); mix=(S+ta)/2; z=diff(x,A,B,mix); print('minus 50/50 S&P+TA-125: %.1f t %.2f'%(5200*z.mean(),nw(z,8)))
