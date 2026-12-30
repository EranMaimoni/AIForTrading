"""Protocol 15: which small companies become five times bigger. Built on half the companies until 2020, locked on the other half from 2021."""
import numpy as np,pandas as pd,sys,small_data as sd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from joblib import Parallel,delayed
f=pd.read_pickle('../data/small.pkl'); X=[c for c in f if c.startswith('f_')]; R=(f.groupby('day')[X].rank(pct=True)-.5).fillna(0); f[X]=R; f['win']=(f.mult>=5)&f.mult.notna(); K=f.mult.notna(); f['fold']=[int(sd.hashlib.md5(('x'+s).encode()).hexdigest(),16)%5 for s in f.sym]
bu=f[K&(f.half==0)&(f.day<'2020-12-31')]; lo=f[K&(f.half==1)&(f.day>='2021-01-01')]; al=f[K&(f.day>='2021-01-01')]
def cl(g,x):
    """difference in the hit rate per unit of rank, errors clustered by company"""
    v=g[x].values; y=g.win.values-g.groupby('day').win.transform('mean').values; b=(v@y)/(v@v); e=pd.Series(v*(y-b*v)).groupby(g.sym.values).sum(); return b,b/((e@e)**.5/(v@v))
def s1(g): return -g.f_size+g.f_fcf+g.f_bp+g.f_op-g.f_low
def s2(g): return g.f_growth+g.f_accel+g.f_margin+g.f_mom12+g.f_volume
def fit(n,tr):
    if n=='average of the significant':
        t={x:cl(tr,x)[1] for x in X}; w={x:np.sign(v) for x,v in t.items() if abs(v)>=2}; return lambda g:sum(g[x]*v for x,v in w.items()) if w else g.f_size*0
    if n=='logistic': m=LogisticRegression(C=.02,max_iter=500).fit(tr[X],tr.win)
    else: m=HistGradientBoostingClassifier(max_depth=3,learning_rate=.04,max_iter=120,min_samples_leaf=150,l2_regularization=20,random_state=0).fit(tr[X],tr.win)
    return lambda g:pd.Series(m.predict_proba(g[X])[:,1],g.index)
N=['average of the significant','logistic','boosting']; FIX={'the published study':s1,'growth story':s2}
def top(g,s,q=.05): return s.groupby(g.day).rank(pct=True,ascending=False)<=q
def stat(g,k): h=g[k]; return dict(n=len(h),names=h.sym.nunique(),hit=100*h.win.mean(),x10=100*(h.mult>=10).mean(),halved=100*(h.mult<=.5).mean(),beat=100*(h.mult>h.spy).mean(),median=h.mult.median(),mean=h.mult.mean(),spy=h.spy.mean())
def oof(n):
    s=pd.Series(0.,bu.index)
    for k in range(5): te=bu.fold==k; s[te]=fit(n,bu[~te])(bu[te]).rank(pct=True)
    return s
def perm(g,s,n=2000,seed=0):
    """companies swap their scores: the whole history of one company goes to another"""
    r=np.random.default_rng(seed); A=pd.DataFrame(dict(sym=g.sym.values,day=g.day.values,s=s.values)).pivot(index='sym',columns='day',values='s'); W=g.pivot(index='sym',columns='day',values='win').reindex(A.index); a=A.values; w=W.values.astype(float); real=hits(a,w); return real,np.mean([hits(a[r.permutation(len(a))],w)>=real for _ in range(n)])
def hits(a,w):
    h=n=0
    for c in range(a.shape[1]):
        ok=np.isfinite(w[:,c])&np.isfinite(a[:,c]); k=max(1,int(.05*np.isfinite(w[:,c]).sum())); i=np.flatnonzero(ok); i=i[np.argsort(-a[i,c])[:k]]; h+=w[i,c].sum(); n+=len(i)
    return h/n
if __name__=='__main__':
    P=np.load('../data/panel_info.npz',allow_pickle=True); d=pd.DatetimeIndex(P['dates']); z=np.load('../data/info.npz',allow_pickle=True); spy=pd.Series(z['spy']).ffill().values
    for g in(bu,lo,al): g['spy']=spy[g.t.values+1+sd.H]/spy[g.t.values+1]
    print('build',len(bu),bu.sym.nunique(),'companies, 5x %.2f%%'%(100*bu.win.mean()),'| locked',len(lo),lo.sym.nunique(),'5x %.2f%%'%(100*lo.win.mean()))
    print('\none at a time, build half: hit rate in the lowest and the highest fifth'); rows={}
    for x in X:
        q=np.floor((bu[x]+.4999)*5).clip(0,4); q2=np.floor((lo[x]+.4999)*5).clip(0,4); rows[x[2:]]=[100*bu.win[q==0].mean(),100*bu.win[q==4].mean(),cl(bu,x)[1],100*lo.win[q2==0].mean(),100*lo.win[q2==4].mean(),cl(lo,x)[1]]
    print(pd.DataFrame(rows,index=['low','high','t','locked low','locked high','locked t']).T.round(2).sort_values('t').to_string())
    S={**{k:v(bu) for k,v in FIX.items()},**dict(zip(N,Parallel(3)(delayed(oof)(n) for n in N)))}; T=pd.DataFrame({k:stat(bu,top(bu,s)) for k,s in S.items()}).T; T.loc['everyone']=stat(bu,bu.win|True); print('\nbuild half, companies it did not see, best 5%\n'+T.round(2).to_string()); best=T.hit.drop('everyone').idxmax(); print('LOCKED CHOICE:',best)
    M={**{k:(v) for k,v in FIX.items()},**{n:fit(n,bu) for n in N}}; L={k:m(lo) for k,m in M.items()}; Q=pd.DataFrame({k:stat(lo,top(lo,s)) for k,s in L.items()}).T; Q.loc['everyone']=stat(lo,lo.win|True); Q['p']=[perm(lo,L[k])[1] if k in L else np.nan for k in Q.index]; print('\nLOCKED half, 2021-2023 entries, best 5%\n'+Q.round(3).to_string())
    Q=pd.DataFrame({k:stat(al,top(al,m(al))) for k,m in M.items()}).T; Q.loc['everyone']=stat(al,al.win|True); print('\nall companies, 2021-2023 entries (secondary)\n'+Q.round(2).to_string())
    import pickle; pickle.dump(dict(best=best,locked={k:lo.index[top(lo,s)] for k,s in L.items()},score_now={k:m(f[f.day==f.day.max()]) for k,m in M.items()}),open('../data/small_out.pkl','wb'))
