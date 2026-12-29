import numpy as np,pandas as pd,re
D,N=pd.read_pickle('../data/il.pkl'); C=pd.read_pickle('../data/country.pkl')
fx=C['ILS=X'].dropna(); e=C['EIS'].dropna()
ta=D['^TA125.TA']; x=pd.DataFrame({'ta':ta,'fx':fx,'eis':e,'etf':D['TCH-F2.TA']}).sort_index().ffill()
m=x.resample('ME').last(); a=(m.ta/m.fx).pct_change(); b=m.eis.pct_change(); g=(a-b).loc['2008-05':]; print('TA125 in $ vs EIS since 5/2008: corr %.3f gap/yr %.1f%%'%(a.loc['2008-05':].corr(b),1200*g.mean()))
q=m.loc['2019-09':]; print('TA125 vs its ETF since 9/2019: index %.1f%% ETF %.1f%% a year'%tuple(100*((q[c].iloc[-1]/q[c].iloc[0])**(12/(len(q)-1))-1) for c in('ta','etf')))
for s in('^TA125.TA','TA35.TA','TA90.TA'):
    z=D[s]; r=z.pct_change(); gap=z.index.to_series().diff().dt.days; print(s,'days per year',z.groupby(z.index.year).size().to_dict(),'gaps>14d',[(str(k.date()),int(v)) for k,v in gap[gap>14].items()][:8],'moves>9%',[(str(k.date()),round(v,2)) for k,v in r[r.abs()>.09].items()][:12])
bond=re.compile(r'bond|gov|treasury|CPI|makam|corporate|iboxx|deposit|money|shekel|fixed|T-?bill|credit|note',re.I); lev=re.compile(r'short|leverag|x ?[23]|\*[23]|long',re.I)
c={'bond':[],'lev':[],'other':[]}
for s in D:
    if '-' not in s: continue
    n=N[s][0]; c['bond' if bond.search(n) else 'lev' if lev.search(n) else 'other'].append(s)
print({k:len(v) for k,v in c.items()})
f=0
for s in c['other']:
    r=D[s].pct_change(); w=[(str(k.date()),round(v,2)) for k,v in r[r.abs()>.15].items()]; print(s,'|',re.sub(r'.*?(SAL|Sal|ETF|Etf|Yltf|YLETF)\b','',N[s][0])[:62],'|',str(D[s].index[0])[:7],len(D[s]),'vol',int(N[s][2] or 0),w[:3] if w else '')
