"""Protocol 26: the seventy bots with several parameters each, against their first versions.  python combo_rounds.py run A|B | show"""
import sys,pickle,numpy as np,pandas as pd,trader_rounds as R
from concurrent.futures import ProcessPoolExecutor
def old(names):
    import league_rounds as LR; return LR.play(names)
def new(names):
    import ideas_rounds as I; e,tr=I.play(names); q=pd.DataFrame(tr,columns=['book','return_pct','symbol','sessions'] if not tr else None); return e,{k:((q.book==k).sum(),q.return_pct[q.book==k].mean(),q.return_pct[q.book==k].tolist()) for k in e}
if __name__=='__main__':
    from bot import league as G,ideas as N
    n=G.strategies(G.new_books()); A=[k for k in n if k not in G.IDEAS]; B=[k for k in n if k in G.IDEAS]
    if sys.argv[1]=='run':
        f,z=(old,A) if sys.argv[2]=='A' else (new,B)
        with ProcessPoolExecutor(4) as p: O=list(p.map(f,[z[i::4] for i in range(4)]))
        pickle.dump((pd.concat([o[0] for o in O],axis=1)[z],{k:v for o in O for k,v in o[1].items()}),open(f'../data/combo_{sys.argv[2]}.pkl','wb')); print('done')
    else:
        from rounds import nw
        import json
        O=[pickle.load(open(f'../data/combo_{k}.pkl','rb')) for k in 'AB']; e=pd.concat([o[0] for o in O],axis=1); m=O[0][1]|O[1][1]; Q=[pickle.load(open(f'../data/league_{p}.pkl','rb'))[0] for p in range(3)]; w=pd.concat(Q+[pickle.load(open('../data/ideas_out.pkl','rb'))[0]],axis=1); S=pd.Series(R.spyline(('2019-07-01','2026-12-28')),e.index); lg=lambda s:np.log(s).diff().fillna(np.log(s.iloc[0])); c=lambda x:100*(np.exp(x.sum()*252/len(x))-1); wk=lambda x:x.groupby(np.arange(len(x))//5).sum().values; s=lg(S); g=lambda E,k:lg(E[k]/5e4); H=(slice('2019','2026'),slice('2019','2022'),slice('2023','2026')); T={}
        for k in n: a,b=g(e,k),g(w,k); v=np.exp(a.cumsum()); u=np.exp(b.cumsum()); T[k]=[*[c(a[h]) for h in H],100*(v/v.cummax()-1).min(),nw(wk(a-s)),m[k][0],*[c(b[h]) for h in H],100*(u/u.cummax()-1).min(),nw(wk(a-b))]
        T=pd.DataFrame(T,index=['new','a','b','fall','t','trades','old','olda','oldb','oldfall','t new-old']).T; print(T.sort_values('new',ascending=False).round(1).to_string()); print('SPY',[round(c(s[h]),1) for h in H]); print('better: all %d, first %d, second %d of %d'%(*[(T[x]>T[y]).sum() for x,y in(('new','old'),('a','olda'),('b','oldb'))],len(T))); print('median',T[['new','old','a','olda','b','oldb','fall','oldfall']].median().round(1).to_dict()); print('above SPY',{x:int((T[x]>c(s[h])).sum()) for x,h in(('new',H[0]),('old',H[0]),('a',H[1]),('olda',H[1]),('b',H[2]),('oldb',H[2]))},'both halves',[k for k in n if T.a[k]>c(s[H[1]]) and T.b[k]>c(s[H[2]])])
        av=lambda E:np.log(np.mean([np.exp(g(E,k).cumsum()) for k in n],axis=0)); d=pd.Series(np.diff(np.r_[0,av(e)])-np.diff(np.r_[0,av(w)])); print('average of all, new minus old %+.1f a year t %.2f'%(5200*wk(d).mean(),nw(wk(d))))
        ef=lambda E:(lambda z:round(z.sum()**2/(z**2).sum(),1))(np.linalg.eigvalsh(pd.DataFrame({k:g(E,k)-s for k in n}).corr().fillna(0).values)); print('independent bets new %.1f old %.1f'%(ef(e),ef(w)))
