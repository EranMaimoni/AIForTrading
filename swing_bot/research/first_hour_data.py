"""Protocol 29, data: the purchases of the simulated trader and hourly bars since February 2024."""
import sys,pickle,time,numpy as np,pandas as pd,trader_info as TI,trader_rounds as R,trader_funds as U
from concurrent.futures import ThreadPoolExecutor
from bot import prices as X
def bars(s):
    for k in range(4):
        try:
            r=X._session().get(X.URL.format(s.replace('.','-')),params={'range':'730d','interval':'60m','includePrePost':'false'},timeout=30)
            if r.status_code in(400,404,422): return s,None
            if r.status_code==429: time.sleep(10*(k+1)); continue
            j=r.json()['chart']['result'][0]; q=j['indicators']['quote'][0]
            return s,pd.DataFrame({k:q[k] for k in('open','high','low','close')},index=pd.to_datetime(j['timestamp'],unit='s',utc=True).tz_convert('America/New_York')).astype('float32')
        except Exception: time.sleep(1+k)
    return s,None
if __name__=='__main__':
    if sys.argv[1]=='trades':
        _,e,tr=TI.go(({'short':'S2+best','medium':'M3+sum'},('2019-07-01','2026-12-28'),None)); print(tr[0]); pickle.dump(tr,open('../data/fh_trades.pkl','wb')); print(len(tr),'N0',U.N0,[k for k in R.P if R.P[k].ndim==1])
    if sys.argv[1]=='bars':
        want=[l for l in open('../data/fh_symbols.txt').read().split()]; t=time.time()
        with ThreadPoolExecutor(12) as p: got={s:b for s,b in p.map(bars,want) if b is not None}
        pickle.dump(got,open('../data/fh_bars.pkl','wb')); print(len(want),'asked',len(got),'came',round(time.time()-t),'s')
