"""After the verdict of protocol 18a: attempts to break the dual-listed result. Exploratory."""
import pickle,numpy as np,pandas as pd,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import dual_rounds as m
from rounds import nw
O=m.O; X=[]
for s,(a,b) in O.items(): X.append(pd.DataFrame(dict(s=s,d=a.index,low=a.low.values/a.open.values-1,high=a.high.values/a.open.values-1,nexto=(a.open*a.factor).shift(-1).values/(a.open*a.factor).values-1,turn=(a.dollar_volume/100).rolling(250,min_periods=100).median().shift().values)))
G=m.G.merge(pd.concat(X),on=['s','d']); cal=m.cal; half=m.half
def run(h,c,r='day'):
    n=h.groupby('d').s.transform('count'); w=np.minimum(1/n,.25); x=(w*(h[r]-2*c)).groupby(h.d).sum().reindex(cal).fillna(0); return x
def line(t,h,c,r='day'): x=run(h,c,r); a,b=x[x.index<half],x[x.index>=half]; print(f'{t:44}','build %6.1f/%4.0f t %5.2f | locked %6.1f/%4.0f t %5.2f | gross a trade %.2f / %.2f | trades a year %.0f'%(*m.yr(a),nw(a.values),*m.yr(b),nw(b.values),100*h[r][h.d<half].mean(),100*h[r][h.d>=half].mean(),(h.d>=half).sum()/len(b)*250))
H=G[G.gap<-.005]
print('A. how much may a trade cost (x 0.5%), per side'); [line('  %.2f%%'%(100*c),H,c) for c in(0,.0003,.0005,.0007,.001,.0012,.0015)]
print('B. can it really be bought? cost 0.05%'); print('  later the same day it traded below the open in %.0f%% of cases'%(100*(H.low<-.0005).mean()))
line('  filled only if it later trades 0.05% lower',H[H.low<-.0005],.0005); line('  filled only if it later trades 0.20% lower',H[H.low<-.002],.0005); L=H.assign(late=(1+H.day)/1.002-1); line('  everybody pays 0.20% above the open',L,.0005,'late')
print('C. by size of the stock, cost 0.05%'); line('  turnover above 40M ILS a day',H[H.turn>4e7],.0005); line('  15-40M',H[H.turn.between(1.5e7,4e7)],.0005); line('  5-15M',H[H.turn<1.5e7],.0005)
print('D. is it only a falling market that bounces? all stocks, all days, open to close: %.2f%%; days when the stock fell in New York but opened AT parity: %.2f%%'%(100*G.day.mean(),100*G.day[(G.gap.abs()<.002)&(G.move<-.01)].mean()))
same=G.groupby('d').day.transform('mean'); print('   the bought stock minus the other dual-listed stocks the same day: build %.2f%%, locked %.2f%%'%tuple(100*(H.day-same[H.index])[k].mean() for k in(H.d<half,H.d>=half)))
print('E. by year, cost 0.05%'); x=run(H,.0005); print((100*((1+x).groupby(x.index.year).prod()-1)).round(0).astype(int).to_dict())
print('F. by stock, gross a trade in the locked half'); q=H[H.d>=half].groupby('s').day.agg(['mean','count']); print({s:(round(100*a,2),int(n)) for s,(a,n) in q.sort_values('count',ascending=False).iterrows()})
print('G. invested on average %.0f%% of the money, days with a trade %.0f%%'%(100*np.minimum(H[H.d>=half].groupby('d').s.count()*.25,1).reindex(cal[cal>=half]).fillna(0).mean(),100*H[H.d>=half].d.nunique()/(cal>=half).sum()))
