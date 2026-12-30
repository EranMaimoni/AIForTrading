"""How large must the account be for 2.5 dollars an order to be negligible?"""
import pickle,dataclasses,numpy as np,trader_rounds as R
from trader_rounds import T
from concurrent.futures import ProcessPoolExecutor
def f(a):
    cap,com,span=a; R.X=pickle.load(open('../data/trader_x.pkl','rb')) if not hasattr(R,'X') else R.X; R.BR=R.Bars() if not hasattr(R,'BR') else R.BR; R.SP=pickle.load(open('../data/trader_spy.pkl','rb')); T.COMMISSION=com
    for s in T.SLEEVES.values(): s['rules']=dataclasses.replace(s['rules'],commission=com)
    e,tr=R.simulate(R.X,R.BR,R.SP,None,*span,capital=cap); y=e.sum(axis=1).values/cap; s=R.spyline(span); return cap,com,span,R.stat(y),R.against(y,s),{k:round(R.stat(e[k].values/(cap*T.SLEEVES[k]['share']))[0],1) for k in e},len(tr),R.stat(s)
if __name__=='__main__':
    J=[(c,m,s) for s in(R.A0,R.B0,('2019-07-01','2026-12-28')) for c,m in((1e4,2.5),(1e5,2.5),(2.5e5,2.5),(5e5,2.5),(1e6,2.5),(1e6,0.))]
    with ProcessPoolExecutor(4) as p:
        for c,m,s,a,g,k,n,q in p.map(f,J): print(s[0][:4],f'{c:>9,.0f} commission {m}: %.2f/%.0f against SPY %+.1f t %.2f | SPY %.1f/%.0f'%(*a,*g,*q),k,n)
