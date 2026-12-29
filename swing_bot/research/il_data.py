"""Tel Aviv indexes and every exchange-traded fund of the Israeli fund houses that Yahoo knows. Coverage and faults only."""
import requests,threading,time,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
_l=threading.local()
def get(s,tries=3):
    if not hasattr(_l,'s'): _l.s=requests.Session(); _l.s.headers['User-Agent']='Mozilla/5.0'
    for i in range(tries):
        try:
            r=_l.s.get('https://query1.finance.yahoo.com/v8/finance/chart/'+s,params={'period1':0,'period2':1798600000,'interval':'1d','events':'div,splits'},timeout=20)
            if r.status_code==404: return s,None,None
            if r.status_code==429: time.sleep(10*(i+1)); continue
            j=r.json()['chart']['result'][0]
            if 'timestamp' not in j: return s,None,None
            k=j['indicators']; c=k['adjclose'][0]['adjclose'] if k.get('adjclose') else k['quote'][0]['close']; d=pd.to_datetime(np.array(j['timestamp'])+j['meta'].get('gmtoffset',7200),unit='s').normalize(); x=pd.Series(c,d,dtype=float).dropna(); v=pd.Series(k['quote'][0].get('volume'),d,dtype=float); m=j['meta']
            return s,x[~x.index.duplicated(keep='last')],(m.get('longName') or m.get('shortName') or '',m.get('currency'),float(v.tail(250).median()) if len(v) else 0)
        except Exception: time.sleep(1+i)
    return s,None,None
if __name__=='__main__':
    S=['^TA125.TA','TA35.TA','^TA35.TA','TA90.TA','^TA90.TA']+[f'{p}{i}.TA' for p,n in (('TCH-F',200),('KSM-F',260),('HRL-F',310),('MTF-F',140),('IBI-F',200),('MORE-S',40),('YELN-F',10)) for i in range(1,n+1)]
    t=time.time(); D,N={},{}
    with ThreadPoolExecutor(12) as p:
        for s,x,m in p.map(get,S):
            if x is not None and len(x)>60: D[s]=x; N[s]=m
    pd.to_pickle((D,N),'../data/il.pkl'); print('asked',len(S),'found',len(D),round(time.time()-t),'s')
    for s,x in D.items(): print(s,'|',N[s][0][:95],'|',N[s][1],x.index[0].date(),x.index[-1].date(),len(x))
