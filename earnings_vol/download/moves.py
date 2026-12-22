import json,time,pandas as pd,urllib.request as U
from concurrent.futures import ThreadPoolExecutor as T
s=json.load(open('s1.json'));ev=pd.read_csv('events.csv')
e=pd.DataFrame(s['earn']).drop_duplicates().dropna(subset=['when']);e['date']=pd.to_datetime(e.date)
def px(t):
    for i in range(4):
        try:
            r=json.load(U.urlopen(U.Request(f"https://query1.finance.yahoo.com/v8/finance/chart/{t.replace('.','-')}?period1=1575158400&period2=1797897600&interval=1d",headers={'User-Agent':'Mozilla/5.0'}),timeout=20))['chart']['result'][0]
            return pd.Series(r['indicators']['quote'][0]['close'],index=pd.to_datetime(r['timestamp'],unit='s').normalize()).dropna()
        except Exception as x: err=repr(x);time.sleep(1+i)
    print(t,err[:60])
S=sorted(ev.sym.unique())
with T(4) as x: P=dict(zip(S,x.map(px,S)))
out=[]
for r in e[e.act_symbol.isin(S)].itertuples():
    p=P[r.act_symbol]
    if p is None: continue
    i=p.index.searchsorted(r.date,'right' if 'After' in r.when else 'left')
    if 0<i<len(p) and (p.index[i]-p.index[i-1]).days<7: out.append((r.act_symbol,r.date,p.iloc[i]/p.iloc[i-1]-1))
m=pd.DataFrame(out,columns=['sym','ann','move']);m.to_csv('moves.csv',index=False)
print(len(S),'symbols',m.sym.nunique(),'with prices',len(m),'moves; abs mean',m.move.abs().mean())
n=m[m.ann<'2022-01-01'].groupby('sym').size();print('pre-2022 history count',n.describe().round(1).to_dict())
