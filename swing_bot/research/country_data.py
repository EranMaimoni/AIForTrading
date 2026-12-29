"""Country funds in dollars, with dividends, plus the Tel Aviv index and the shekel. Coverage only, no returns."""
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from yahoo import fetch
S='EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWU EWW EWY EWT EWZ EZA FXI EIS TUR THD ECH EPU EIDO EPOL INDA PIN EPHE KSA NORW EFNL EDEN GREK ARGT VNM ENZL UAE QAT RSX ERUS ^TA125.TA TA35.TA ILS=X ILSUSD=X'.split()
def g(s):
    try: return s,fetch(s,'1990-01-01','2026-12-29')
    except Exception as e: return s,(str(e)[:80],None)
out={}
with ThreadPoolExecutor(6) as p:
    for s,(st,d) in p.map(g,S):
        if d is None or not len(d): print(s,'NONE',st); continue
        d=d[d.index<='2026-12-28']; out[s]=d.adj; r=d.adj.pct_change(); z=(d.c.pct_change()==0).mean()
        print(s,d.index[0].date(),d.index[-1].date(),len(d),'adj' if abs(d.adj.iloc[0]/d.c.iloc[0]-1)>.01 else 'price only','unchanged days %.0f%%'%(100*z),'moves>20%:',[(str(k.date()),round(v,2)) for k,v in r[r.abs()>.2].items()][:5])
pd.DataFrame(out).to_pickle('../data/country.pkl')
if '^TA125.TA' in out and 'EIS' in out:
    fx=out.get('ILS=X'); x=pd.DataFrame({'ta':out['^TA125.TA'],'fx':fx,'eis':out['EIS']}).ffill().loc['2008-04-01':].resample('ME').last(); q=(x.ta/x.fx).pct_change(); e=x.eis.pct_change(); print('TA-125 in dollars vs EIS: monthly correlation %.3f, average gap per year %.1f%%'%(q.corr(e),1200*(q-e).mean()))
