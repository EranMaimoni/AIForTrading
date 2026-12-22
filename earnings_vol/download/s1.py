from dl import q
import pandas as pd,random,json
from concurrent.futures import ThreadPoolExecutor as T
top=q('stocks',"SELECT act_symbol,close*volume dv FROM ohlcv WHERE date='2021-12-15' ORDER BY dv DESC LIMIT 420")
print(len(top),[r['act_symbol'] for r in top[:15]],flush=True)
syms=[r['act_symbol'] for r in top]
def dq(y,m):
    ds=pd.bdate_range(f'{y}-{m:02d}-01',pd.Timestamp(y,m,1)+pd.offsets.QuarterEnd(0))
    return q('options',"SELECT date FROM volatility_history WHERE act_symbol='AAPL' AND date IN ("+','.join(f"'{d.date()}'" for d in ds)+")")
def eq(b): return q('earnings',"SELECT * FROM earnings_calendar WHERE act_symbol IN ("+','.join(f"'{s}'" for s in b)+")")
with T(6) as x:
    e=[x.submit(eq,syms[i:i+30]) for i in range(0,len(syms),30)]
    d=[x.submit(dq,y,m) for y in range(2022,2027) for m in(1,4,7,10)]
    e=[r for f in e for r in (f.result() or print('MISSING E') or [])]
    d=[r['date'] for f in d for r in (f.result() or print('MISSING D') or [])]
json.dump(dict(syms=syms,earn=e,dates=sorted(d)),open('s1.json','w'))
print(len(e),len({r['act_symbol'] for r in e}),len(d))
print(pd.Series(d).str[:4].value_counts().sort_index().to_dict())
print(pd.Series([r['when'] for r in e]).value_counts(dropna=False).to_dict())
