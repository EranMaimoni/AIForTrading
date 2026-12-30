import sys,pickle,numpy as np,pandas as pd,ideas_rounds as I
from ideas_rounds import *
from rounds import nw
def go(a):
    n,ban,lag=a
    if ban or lag:
        old=N.score; import collections; hist=collections.deque(maxlen=lag+1)
        def score(name,x,c,season):
            s=old(name,x,c,season); s=s[~s.index.isin([si[b] for b in ban])]; hist.append(s); return hist[0][hist[0].index.isin(x.index)]
        N.score=score
    return a,play([n])
if __name__=='__main__':
    J=[('newcomers',(),0),('giants',(),0),('giants',('NVDA',),0),('giants',('NVDA','TSLA'),0),('giants',('NVDA','TSLA','AMD','MU','SMCI','PLTR'),0),('giants',(),4),('giants',(),26)]
    spy=pd.Series(R.spyline(ALL)); lg=lambda s:np.log(s).diff().fillna(np.log(s.iloc[0])); wk=lambda x:x.groupby(np.arange(len(x))//5).sum().values; S=lg(spy); c=lambda x:100*(np.exp(x.sum()*252/len(x))-1)
    with ProcessPoolExecutor(4) as p:
        for a,(e,tr) in p.map(go,J):
            L=lg(e.iloc[:,0]/5e4); D=e.index; L.index=D; v=np.exp(L.cumsum()); q=pd.DataFrame(tr); print(a,'all %.1f | %.1f | %.1f fall %.0f t %.2f trades %d'%(c(L),c(L[:'2022']),c(L['2023':]),100*(v/v.cummax()-1).min(),nw(wk(L.reset_index(drop=True)-S)),len(q)))
            if a[0]=='giants' and a[1]==() and a[2]==0: y=pd.Series(S.values,D); print('   by year',{k:(round(100*(np.exp(L[L.index.year==k].sum())-1)),round(100*(np.exp(y[y.index.year==k].sum())-1))) for k in range(2019,2027)}); q['s']=[syms[k] for k in q.symbol]; print('   best trades',[(r.s,r.entry,r.exit,round(r.return_pct)) for r in q.nlargest(8,'pnl').itertuples()])
            if a[0]=='newcomers': q['s']=[syms[k] for k in q.symbol]; print('   ',q.return_pct.describe().round(1).to_dict(),q.s.sample(12,random_state=1).tolist())
