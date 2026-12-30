"""What happened a year after every single purchase, and who qualifies now."""
import numpy as np,pandas as pd,turn_rounds as t,slow_rounds as s
D=s.D; H,off=t.history(); wk=s.wk; rows=D.rows[wk]; allr=np.unique(np.r_[t.weekly_rows(s.d[:rows[0]])[:-1]+off,rows+off]); near,turn,_=t.signals(H,None,allr); at=np.searchsorted(allr,rows+off); Q,EP=s.Z['quality'],s.Z['ep']; C=s.C.values; spy=pd.Series(D.spy).ffill().values; got={'all three, weekly 30':[],'near + weekly 30, any company':[],'every stock':[]}; now=[]
for q,w in enumerate(wk):
    r=np.arange(D.start[w],D.start[w+1]); i=D.i[r]; E=(pd.Series(Q[r]).rank(pct=True).values>.7)&(EP[r]>0); n=near[at[q],i]; k=turn['weekly 30'][at[q],i]; a=rows[q]+1
    if q>=len(wk)-6: now+=[(str(D.week_date[w].date()),str(s.P['syms'][j])) for j in i[E&n&k]]
    if a+252>=len(C): continue
    y=C[a+252,i]/C[a,i]*np.where(s.LAST[i]<a+247,1-s.hair[i],1); 
    for g,m in zip(got,(E&n&k,n&k,np.ones(len(i),bool))): got[g]+=[(D.week_date[w].year,v,v-spy[a+252]/spy[a]) for v in y[m]]
for g,v in got.items(): v=pd.DataFrame(v,columns=['y','m','x']); print('%-32s n %6d | rose %.0f%% | beat SPY %.0f%% | lost 30%%+ %.0f%% | up 50%%+ %.0f%% | median %+.0f%% mean %+.0f%%'%(g,len(v),100*(v.m>1).mean(),100*(v.x>0).mean(),100*(v.m<=.7).mean(),100*(v.m>=1.5).mean(),100*(v.m.median()-1),100*(v.m.mean()-1)),'| against SPY: median %+.0f%% mean %+.0f%%'%(100*v.x.median(),100*v.x.mean())); print('   by year, count and mean against SPY:',{int(y):(len(h),f'{100*h.x.mean():+.0f}%') for y,h in v.groupby('y')})
print('qualified in the last 6 weeks',now)
