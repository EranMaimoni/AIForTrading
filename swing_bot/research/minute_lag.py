"""Protocol 10b: does the last minute of SPY tell the next minute of others? One-minute bars from Yahoo."""
import numpy as np,pandas as pd,requests,time
from concurrent.futures import ThreadPoolExecutor
now=int(time.time()); S=['SPY','IVV','VOO','QQQ','DIA','IWM','XLK','EWG','EWJ','EIS']
def one(a):
    s,k=a; r=requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}',params=dict(period1=now-(k+1)*7*86400+3600,period2=now-k*7*86400,interval='1m'),headers={'User-Agent':'Mozilla/5.0'},timeout=25)
    if r.status_code!=200: return s,None
    j=r.json()['chart']['result'][0]; return (s,pd.Series(j['indicators']['quote'][0]['close'],index=pd.to_datetime(j['timestamp'],unit='s')).dropna()) if 'timestamp' in j else (s,None)
with ThreadPoolExecutor(5) as p: got=list(p.map(one,[(s,k) for s in S for k in range(4)]))
P=pd.DataFrame({s:pd.concat([x for n,x in got if n==s and x is not None]).groupby(level=0).last() for s in S}).sort_index(); P=P[P.index.second==0]; day=P.index.date; r=np.log(P).groupby(day).diff()*1e4; x=r.SPY; print('days',len(set(day)),'minutes',len(P))
rows={}
for s in S[1:]:
    y=r[s].groupby(day).shift(-1); ok=x.notna()&y.notna(); big=ok&(x.abs()>=x.abs()[ok].quantile(.9)); g=np.sign(x)*y; se=lambda m:g[m].groupby(pd.Index(day)[m]).mean(); rows[s]=[round(np.corrcoef(x[ok],r[s][ok].fillna(0))[0,1],3),round(np.corrcoef(x[ok],y[ok])[0,1],3),round(g[ok&(x!=0)].mean(),3),round(g[big].mean(),3),round(se(big).mean()/(se(big).std()/len(se(big))**.5),1),round(1e4*.01/P[s].iloc[-1],2)]
print(pd.DataFrame(rows,index=['corr same minute','corr next minute','gain bp/trade','gain bp, top 10% moves','t by day','one-cent spread, bp']).T.to_string())
