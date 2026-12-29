"""After the verdict: how much of W12x5 depends on a few funds, on luck, on tax? Exploratory."""
import numpy as np,pandas as pd,fund_rounds as f
import world_rounds
taxed=lambda x,a,b,y: world_rounds.taxed(x[-len(world_rounds.DATES):],a,b,y)      # the same days, both end in December 2026
S=f.STAGES; A,B='2007-01-01',f.B; C=f.clean; out,_=f.simulate(C); z=out['W12x5'][0]
def show(n,x): d=f.diff(x,f.SPX,A,B); print(n,'2007-26 %.1f/%.0f'%f.perf(x,A,B),'2017-26 %.1f'%f.perf(x,*S[3])[0],'minus S&P since 2007 %.1f t %.2f'%(5200*d.mean(),f.nw(d,8)))
show('W12x5',z); show('S&P',f.SPX*1.0000001); show('Nasdaq',f.ndx.values); show('EQ',out['EQ'][0])
def without(cols):
    R=C.copy(); R[[c for c in cols if c in R]]=np.nan; return f.simulate(R)[0]['W12x5'][0]
ark=['ARKK','ARKW','ARKG','ARKQ']; show('without ARK',without(ark)); print('after tax since 2007: W12x5 %.1f S&P %.1f EQ %.1f Nasdaq %.1f'%(taxed(z,A,B,True),taxed(f.SPX,A,B,False),taxed(out['EQ'][0],A,B,False),taxed(f.ndx.values,A,B,False)))
s=pd.Series(z,f.D).loc[A:B]; q=pd.Series(f.SPX,f.D).loc[A:B]; y=pd.DataFrame({'W12x5':(1+s).groupby(s.index.year).prod()-1,'SPX':(1+q).groupby(q.index.year).prod()-1}); y['gap']=y.W12x5-y.SPX; print((100*y).round(0).astype(int).T.to_string()); print('years ahead',int((y.gap>0).sum()),'of',len(y),'| without the best year: gap per year %.1f%%'%(100*y.gap.sort_values()[:-1].mean()))
rng=np.random.default_rng(1); v=[]
for _ in range(8): x=without(list(rng.choice(C.columns,C.shape[1]//2,replace=False))); v.append(f.perf(x,A,B)[0])
print('random half of the funds, CAGR since 2007',np.round(sorted(v),1),'S&P %.1f'%f.perf(f.SPX,A,B)[0])
