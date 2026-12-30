"""Protocol 23: short and medium trades that also need good information about the company."""
import pickle,numpy as np,pandas as pd,trader_rounds as R,trader_funds as U
from trader_rounds import T,P,d
from concurrent.futures import ProcessPoolExecutor
S=['S2','S2+half','S2+best','S2+sum']; M=['M3','M3+half','M3+best','M3+sum']; ALL=('2019-07-01','2026-12-28')
def go(a):
    picks,span,only=a; old=R.simulate; hold={}
    def sim(X,*z,**k):
        last=None; Y={}
        for t in sorted(X):                         # between the weekly decisions the last known score stays in force
            x,c=X[t]; last=c if c is not None else last; Y[t]=(x,c); hold[id(x)]=last
        def choice(n,x,c): return T.choose(n,x,c if c is not None else now['c'])
        now={'c':None}; dec=T.decide
        def decide(books,x,co,*q,**w): now['c']=hold.get(id(x)); return dec(books,x,co,*q,**w)
        T.decide=decide
        try: return old(Y,z[0],z[1],picks,*span,choice=choice,only=only,capital=5e4)
        finally: T.decide=dec
    R.simulate=sim
    try: return a,*U.job(('slot',span,0))[1:]
    finally: R.simulate=old
def line(e,s): y=e.sum(axis=1).values; y=y/y0(e); q=R.spyline(s); return '%.1f/%.0f against SPY %+.1f t %.2f'%(*R.stat(y),*R.against(y,q))
y0=lambda e:sum(5e4*T.SLEEVES[k]['share'] for k in e)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:
        J=[({'short':v},R.A0,'short') for v in S]+[({'medium':v},R.A0,'medium') for v in M]; b={}
        for (k,s,o),e,tr in p.map(go,J):
            y=e.sum(axis=1).values/y0(e); t=R.against(y,R.spyline(s))[1]; print('build',k[o],line(e,s),'trades',len(tr),'mean %+.2f%%'%np.mean([q['return_pct'] for q in tr]))
            if '+' in k[o]: b[o]=max(b.get(o,(-9,'')),(t,k[o]))
        new={o:v[1] for o,v in b.items()}; print('CHOSEN',new); cur={'short':'S2','medium':'M3'}
        J=[(k,s,None) for s in(R.A0,R.B0,ALL) for k in(cur,new)]; O=list(p.map(go,J))
        for i in range(0,6,2):
            s=J[i][1]; print(s[0][:4],'-',s[1][:4],'SPY %.1f/%.0f'%R.stat(R.spyline(s)))
            for n,(a,e,tr) in zip(('current','new'),O[i:i+2]): print(f'  {n:8}',line(e,s),{k:round(R.stat(e[k].values/(5e4*T.SLEEVES[k]["share"]))[0],1) for k in e},'trades',len(tr),{k:round(np.mean([q['return_pct'] for q in tr if q['book']==k]),2) for k in e},'funds',sum(q['symbol']>=U.N0 for q in tr))
            print('   new minus current %+.1f t %.2f'%R.against(O[i+1][1].sum(axis=1).values/5e4,O[i][1].sum(axis=1).values/5e4))
