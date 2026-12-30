"""Exploratory: follow the good, drop those who weaken. 1) fund managers 1998-2026 (survivors only). 2) how long a record must be, by simulation."""
import pickle,numpy as np,pandas as pd
F=pickle.load(open('../data/funds_raw.pkl','rb')); print(type(F),len(F)); 
def ser(x):
    if isinstance(x,pd.DataFrame): return x['close']*x['factor'] if 'factor' in x else x.iloc[:,0]
    return x if isinstance(x,pd.Series) else None
P=F if isinstance(F,pd.DataFrame) else pd.DataFrame({k:ser(v) for k,v in F.items() if ser(v) is not None}); P.index=pd.to_datetime(P.index); M=P.resample('ME').last().pct_change(fill_method=None); print(M.shape,M.index[0].date(),M.index[-1].date(),[c for c in M.columns if c in('SPY','VFINX','^SP500TR')])
import sys; sys.path.insert(0,'/home/user/AIForTrading/swing_bot'); from bot.prices import fetch
b=fetch('VFINX','1990-01-01','2026-12-29'); s=(b.close*b.factor).resample('ME').last().pct_change().reindex(M.index); X=M.drop(columns=[c for c in M.columns if c in('SPY','VFINX')]).sub(s,axis=0); X=X.where(X.abs()<.5)
print('past record -> the next 12 months, against the S&P 500, a year. rank correlation by year')
for n in(12,36,60):
    r=[];t=[];l=[]
    for k in range(n,len(X)-12,12):
        a=X.iloc[k-n:k]; z=X.iloc[k:k+12]; ok=a.notna().all()&z.notna().all()
        if ok.sum()<40: continue
        q=a.loc[:,ok].mean(); w=z.loc[:,ok].sum(); r.append(q.rank().corr(w.rank())); t.append(w[q.rank(pct=True)>.8].mean()); l.append(w[q.rank(pct=True)<=.2].mean())
    r,t,l=map(np.array,(r,t,l)); T=lambda x:x.mean()/x.std(ddof=1)*len(x)**.5; print(f'{n:3} months: correlation {r.mean():+.2f} (t {T(r):.1f}, {len(r)} years) | best fifth {100*t.mean():+.1f}% (t {T(t):.1f}) | worst fifth {100*l.mean():+.1f}% | difference t {T(t-l):.1f} | best fifth beat the S&P in {100*(t>0).mean():.0f}% of years')
# the rule of the user: follow the 10 best of the last 36 months, drop whoever falls out of the best third
held=[]; out=[]
for k in range(36,len(X)):
    a=X.iloc[k-36:k]; ok=a.notna().all()&X.iloc[k].notna(); 
    if ok.sum()<40: continue
    q=a.loc[:,ok].mean().rank(pct=True); held=[h for h in held if h in q and q[h]>2/3]; held+=[c for c in q.sort_values(ascending=False).index if c not in held][:10-len(held)]; out.append((X.index[k],X.iloc[k][held].mean(),X.iloc[k][q.index].mean()))
o=pd.DataFrame(out,columns=['d','x','all']).set_index('d'); T=lambda x:x.mean()/x.std()*len(x)**.5; print('follow 10, drop who leaves the best third: %.1f%% a year against the S&P, t %.2f | all managers %.1f%% | since %s | by period'%(1200*o.x.mean(),T(o.x),1200*o['all'].mean(),o.index[0].date()),{f'{a}-{a+4}':round(1200*o.x[str(a):str(a+4)].mean(),1) for a in range(2002,2027,5)})
rng=np.random.default_rng(3); print('\nsimulation: 200 recommenders, 20 picks a year each, a pick strays 35% a year from the index; true edge: 28% +5, 16% 0, 56% -5 a year')
for yrs in(1,3,5,10):
    e=[];g=[]
    for _ in range(3000): m=rng.choice([.05,0,-.05],200,p=[.28,.16,.56]); rec=m+rng.normal(0,.35/np.sqrt(20*yrs),200); top=np.argsort(-rec)[:10]; e.append(m[top].mean()); g.append((m[top]>0).mean())
    print(f'  record of {yrs:2} years: {100*np.mean(g):.0f}% of the 10 best are truly good, true edge {100*np.mean(e):+.1f}% a year')
