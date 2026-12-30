import sys,pathlib,numpy as np,pandas as pd
import trader_funds as U,trader_rounds as R; from bot import chart
from concurrent.futures import ProcessPoolExecutor
def go(y):
    s=(f'{y}-01-01',f'{y}-12-28' if y==2026 else f'{y}-12-31'); _,e,tr=U.job(('slot',s,0)); return y,e.sum(axis=1)/5e4,pd.Series(R.spyline(s),e.index),len(tr)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p: O=list(p.map(go,range(2020,2027)))
    for y,e,q,n in O: print(y,'bot %+.1f SPY %+.1f trades %d'%(100*(e.iloc[-1]-1),100*(q.iloc[-1]-1),n))
    y,e,q,n=O[-1]; f=lambda s:(100*(s/s.shift().fillna(1)-1)).round(3); z=pd.DataFrame({'date':[str(t.date()) for t in e.index],'trader_day_pct':f(e).values,'spy_day_pct':f(q).values}); p=pathlib.Path('../demo_c'); p.mkdir(exist_ok=True); z.to_csv(p/'equity.csv',index=False); print(chart.draw(p,'דוגמה בלבד: סימולציה של 2026, לא תוצאה אמיתית'))
