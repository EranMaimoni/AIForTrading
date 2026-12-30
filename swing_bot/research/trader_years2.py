"""The trader of protocol 26, year by year."""
import numpy as np,pandas as pd,trader_info as TI,trader_rounds as R
from concurrent.futures import ProcessPoolExecutor
if __name__=='__main__':
    J=[({'short':'S2+best','medium':'M3+sum'},(f'{y}-01-01',f'{y}-12-28' if y==2026 else f'{y}-12-31'),None) for y in range(2020,2027)]
    with ProcessPoolExecutor(4) as p:
        for a,e,tr in p.map(TI.go,J): y=e.sum(axis=1).values/5e4; q=R.spyline(a[1]); print(a[1][0][:4],'bot %+.1f SPY %+.1f trades %d'%(100*(y[-1]-1),100*(q[-1]-1),len(tr)))
