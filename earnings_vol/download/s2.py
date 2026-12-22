"""Pick universe/events, download entry chains then exit chains."""
from dl import q
import json,random,pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor as T
s=json.load(open('s1.json'))
_t=json.load(open('spy.json'))['chart']['result'][0]['timestamp']
trading=pd.to_datetime(_t,unit='s').normalize()
snaps=pd.DatetimeIndex(sorted(set(s['dates']))).intersection(trading)
e=pd.DataFrame(s['earn']).drop_duplicates();e['date']=pd.to_datetime(e.date)
liquid=[x for x in s['syms'] if x in set(e.act_symbol)][:300]
uni=sorted(random.Random(7).sample(liquid,120))
e=e[e.act_symbol.isin(uni)&(e.date>='2022-01-01')&(e.date<='2026-12-18')]
print('universe',len(uni),'events',len(e),'no timing',e.when.isna().sum())
e=e.dropna(subset=['when'])
rows=[]
for r in e.itertuples():
    amc='After' in r.when
    # snapshot is end of day: AMC may use day D for entry; BMO must use < D
    i=snaps.searchsorted(r.date,'right' if amc else 'left')-1
    if i<0 or i+1>=len(snaps): continue
    en,ex=snaps[i],snaps[i+1]
    if (ex-en).days>5 or (r.date-en).days>4: continue
    rows.append((r.act_symbol,r.date,'AMC' if amc else 'BMO',en,ex))
ev=pd.DataFrame(rows,columns=['sym','ann','timing','entry','exit']);ev.to_csv('events.csv',index=False)
print('usable',len(ev));print((ev.exit-ev.entry).dt.days.value_counts().to_dict(),flush=True)
C="date,act_symbol,expiration,strike,call_put,bid,ask"
def ent(b):
    w=" OR ".join(f"(date='{r.entry.date()}' AND act_symbol='{r.sym}' AND expiration<='{(r.entry+pd.Timedelta(days=45)).date()}')" for r in b)
    return get(ent,b,f"SELECT {C} FROM option_chain WHERE ({w}) AND ABS(delta) BETWEEN 0.015 AND 0.985")
def exi(b):
    w=" OR ".join(f"(date='{r.exit.date()}' AND act_symbol='{r.sym}' AND expiration<='{(r.entry+pd.Timedelta(days=30)).date()}')" for r in b)
    return get(exi,b,f"SELECT {C} FROM option_chain WHERE {w}")
def get(fn,b,sql):
    try: r=q('options',sql)
    except SystemExit: r=None
    if r is None:
        if len(b)==1: print('FAILED',b[0].sym,b[0].entry);return []
        m=len(b)//2;return fn(b[:m])+fn(b[m:])
    return r
L=list(ev.sort_values(['entry','sym']).itertuples())
def go(fn,n,name):
    bs=[L[i:i+n] for i in range(0,len(L),n)];out=[]
    with T(8) as x:
        for i,r in enumerate(x.map(fn,bs)):
            out+=r
            if i%10==0:print(name,i,'/',len(bs),len(out),flush=True)
    pd.DataFrame(out).to_csv(name+'.csv.gz',index=False)
import sys
go({'entry':ent,'exit':exi}[sys.argv[1]],int(sys.argv[2]),sys.argv[1])
