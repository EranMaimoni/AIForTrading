import sys,requests,pandas as pd,pickle; sys.path.insert(0,'/home/user/AIForTrading/swing_bot'); from bot.prices import parse,fetch; from concurrent.futures import ThreadPoolExecutor
S="TEVA NICE ESLT TSEM NVMI CAMT ORA ICL FORTY MGIC SPNS ENLT KEN GILT AUDC ALLT EVGN CEL PTNR KMDA TATT ORMP BWAY PERI LPSN PRGO OPK SILC RDCM NVTS ELTK ITRN PLX BLRX CGEN MTDS AFI OPC".split()
def il(s):
    r=requests.get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}.TA',params=dict(period1=1072915200,period2=1798650000,interval='1d',events='div,splits'),headers={'User-Agent':'Mozilla/5.0'},timeout=25)
    if r.status_code!=200: return None
    j=r.json()['chart']['result'][0]; return parse(j) if 'timestamp' in j else None
def f(s):
    try: a=il(s)
    except Exception as e: return s,None,None
    return s,a,(fetch(s,'2004-01-01','2026-12-29',tries=2) if a is not None else None)
out={s:(a,b) for s,a,b in ThreadPoolExecutor(6).map(f,S) if a is not None and b is not None and len(a)>300}; fx=fetch('ILS=X','2003-12-01','2026-12-29'); pickle.dump((out,fx),open('../data/dual.pkl','wb'))
for s,(a,b) in out.items(): x=a.close.asof(pd.Timestamp('2026-06-15'))/b.close.asof(pd.Timestamp('2026-06-14'))/fx.close.asof(pd.Timestamp('2026-06-14')); print(s,len(a),a.index[0].date(),a.index[-1].date(),'ratio %.2f'%x,'mdv M ILS %.1f'%(a.dollar_volume.tail(250).median()/1e8),'open=close prev %.0f%%'%(100*(a.open==a.close.shift()).mean()),end=' | ')
g=requests.get('https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv',timeout=30); print('\ngold',g.status_code,g.text[:40],g.text[-40:]); open('../data/gold.csv','w').write(g.text)
