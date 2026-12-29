"""Seventh protocol: Tel Aviv indexes, the S&P 500 and the Nasdaq in shekels; then Israeli exchange-traded equity funds."""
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
if __name__=='__main__':
    ST={1:('2005-01-01','2011-12-31'),2:('2012-01-01','2018-12-31'),3:('2019-01-01','2026-12-31')}; A,B='2005-01-01','2026-12-31'; dec=np.flatnonzero(w.decision_mask(days)); dec=dec[dec>=253]
    m=lambda a:P/P.shift(a)-1; rk=lambda x:x.rank(axis=1); WA=(rk(m(21))+rk(m(63))+rk(m(126))+rk(m(252))).values; up=(P>P.rolling(200).mean()).values; vol=R.rolling(126).std().values; m252,m126,m756=m(252).values,m(126).values,m(756).values
    one=lambda x:np.eye(4)[np.argmax(x)]
    def tilt(x): o=np.zeros(4); o[np.argsort(-x,kind='stable')]=[.4,.3,.2,.1]; return o
    RU={'W12':lambda t:one(m252[t]),'W6':lambda t:one(m126[t]),'WA':lambda t:one(WA[t]),'C3':lambda t:one(-(m756[t] if t>=756 else m252[t])),'EQ':lambda t:np.full(4,.25),'MR':lambda t:tilt(WA[t]),'IV':lambda t:(1/vol[t])/(1/vol[t]).sum()}; O={}
    for k,f in RU.items(): a=np.array([f(t) for t in dec]); O[k]=hold(a,dec,R.values,4)[0]; O[k+'T']=hold(a*up[dec],dec,R.values,4)[0]
    lk=[]
    for s in(2,3): v=max(O,key=lambda k:nw(diff(O[k],ST[1][0],ST[s-1][1]),8)); d=diff(O[v],*ST[s]); lk.append(d); print(f'stage {s} locked {v} %.1f/%.0f S&P ILS %.1f/%.0f diff %.1f t %.2f'%(*perf(O[v],*ST[s]),*perf(S,*ST[s]),5200*d.mean(),nw(d,8)))
    d=np.concatenate(lk); print('A VERDICT %.1f t %.2f'%(5200*d.mean(),nw(d,8))); ta=TA.pct_change(fill_method=None).fillna(0).values; rows={}
    for k,x in {**O,'S&P held':S,'Nasdaq held':R.NDX.values,'TA-35 held':R.TA35.values,'TA-90 held':R.TA90.values,'TA-125 held':ta,'50/50 S&P+TA-125':(S+ta)/2,'80/20 S&P+TA-125':.8*S+.2*ta}.items(): z=diff(x,A,B); rows[k]=[*['%.1f/%.0f'%perf(x,*ST[s]) for s in ST],*np.round(perf(x,A,B),1),round(5200*z.mean(),1),round(nw(z,8),2) if k!='S&P held' else 0]
    print(pd.DataFrame(rows,index=['2005-11','2012-18','2019-26','CAGR','DD','-S&P','t']).T.sort_values('CAGR',ascending=False).to_string())
    for i,e in(('TA35.TA','TCH-F1.TA'),('TA90.TA','TCH-F9.TA')): print(i,'vs its fund since 9/2019',[round(perf(L(q).pct_change(fill_method=None).fillna(0).values,'2019-09-01',B)[0],1) for q in(i,e)])
    skip=re.compile(r'bond|gov|treasury|CPI|makam|corporate|iboxx|deposit|money|shekel|fixed|T-?bill|credit|note|short|leverag|\*[23]|long|brent|silver|gold|crude',re.I); bad={'HRL-F77.TA','HRL-F216.TA','HRL-F217.TA','MTF-F95.TA','MTF-F103.TA','MTF-F104.TA'}; c=[s for s in D if '-F' in s or '-S' in s]; c=[s for s in c if not skip.search(N[s][0]) and s not in bad]; X=pd.DataFrame({s:L(s) for s in c}); real=pd.DataFrame({s:D[s].reindex(days).notna() for s in c}); r=X.pct_change(fill_method=None); have=(X.shift(252).notna()&(real.rolling(63).sum()>=30)).values; r0=r.fillna(0).values; wk=(1+r.fillna(0)).rolling(5).apply(np.prod,raw=True)-1
    per=days[dec].to_period('M'); mon=dec[np.r_[per[1:]!=per[:-1],True]]; mon=mon[days[mon]>='2020-12-25']; print('funds',len(c),'eligible',int(have[mon[0]].sum()),int(have[mon[-1]].sum()))
    def pick(t,a,k,sign=1):
        v=np.where(have[t],sign*(X.values[t]/X.values[t-a]-1),np.nan); q=wk.values[t-250:t+1:5]; g=np.flatnonzero(np.isfinite(v)); g=g[np.argsort(-v[g],kind='stable')]; C=np.corrcoef(q[:,g].T); o=[]
        for i in range(len(g)):
            if all(not C[i,j]>.97 for j in o): o.append(i)
            if len(o)==k: break
        z=np.zeros(len(c)); z[g[o]]=1/len(o); return z
    E={k:hold(np.array([pick(t,*a) for t in mon]),mon,r0,3) for k,a in {'W12x5 (locked)':(252,5),'W12x1':(252,1),'W12x20':(252,20),'W6x5':(126,5),'C12x5':(252,5,-1)}.items()}; E['EQ']=hold(np.array([have[t]/have[t].sum() for t in mon]),mon,r0,3); a='2021-01-08'
    for k,x in {**{k:v[0] for k,v in E.items()},'S&P held':S,'Nasdaq held':R.NDX.values,'TA-125 held':ta,'TA-90 held':R.TA90.values}.items(): z=diff(x,a,B); print('%-16s %.1f/%.0f  minus S&P %.1f t %.2f'%(k,*perf(x,a,B),5200*z.mean(),nw(z,8) if k!='S&P held' else 0),{y:round(100*(np.prod(1+x[(days.year==y)&(days>=a)])-1)) for y in range(2021,2027)})
    h=E['W12x5 (locked)'][1][-1]; print('now',{c[i]+' '+N[c[i]][0][-40:]:round(h[i],2) for i in np.flatnonzero(h)})
    print('--- same index: exposed (4D) and hedged (4A), Jan 2020 to now'); per=lambda s:'%.1f/%.0f'%perf(L(s).pct_change(fill_method=None).fillna(0).values,'2020-01-02',B)
    print('index in $: S&P %.1f/%.0f'%perf(us.SPX.values,'2020-01-02',B),'Nasdaq %.1f/%.0f'%perf(us.NDX.values,'2020-01-02',B),'in ILS: S&P %.1f/%.0f'%perf(S,'2020-01-02',B),'Nasdaq %.1f/%.0f'%perf(R.NDX.values,'2020-01-02',B))
    print('S&P exposed',{s:per(s) for s in('TCH-F76.TA','KSM-F80.TA','HRL-F25.TA','MTF-F23.TA','IBI-F65.TA')},'hedged',{s:per(s) for s in('TCH-F11.TA','KSM-F82.TA','MTF-F52.TA')}); print('Nasdaq exposed',{s:per(s) for s in('TCH-F77.TA','KSM-F52.TA','HRL-F26.TA')},'hedged',{s:per(s) for s in('TCH-F4.TA','KSM-F83.TA','HRL-F49.TA')}); print('TA-125',{s:per(s) for s in('TCH-F2.TA','KSM-F74.TA','HRL-F2.TA','MTF-F19.TA','IBI-F42.TA')})
