"""What every bot of the league did in the simulation of 2019-2026, for its tab in the report.  python league_past.py  (after combo_rounds.py run A and run B)"""
import json,pickle,numpy as np,pandas as pd,trader_rounds as R
from bot import league as G
from rounds import nw
O=[pickle.load(open(f'../data/combo_{k}.pkl','rb')) for k in 'AB']; n=O[0][1]|O[1][1]; rnd=pd.concat([pickle.load(open(f'../data/league_{p}.pkl','rb'))[0] for p in range(3)],axis=1); rnd=rnd[[k for k in rnd if k.startswith('random')]]; E=pd.concat([o[0] for o in O],axis=1)
spy=pd.Series(R.spyline(('2019-07-01','2026-12-28')),E.index); lg=lambda s:np.log(s).diff().fillna(np.log(s.iloc[0])); S=lg(spy); c=lambda x:round(float(100*(np.exp(x.sum()*252/len(x))-1)),1); wk=lambda x:x.groupby(np.arange(len(x))//5).sum().values
month=lambda v:[round(float(100*(x-1)),1) for x in v.groupby(v.index.to_period('M')).last()]; fall=lambda v:round(float(100*(v/v.cummax()-1).min())); out={'months':[str(m) for m in E.index.to_period('M').unique()],'spy':month(spy),'spy_year':[c(S),c(S[:'2022']),c(S['2023':])],'spy_fall':fall(spy),'bots':{}}
for k in G.strategies(E.columns): L=lg(E[k]/5e4); v=np.exp(L.cumsum()); out['bots'][k]={'year':[c(L),c(L[:'2022']),c(L['2023':])],'fall':fall(v),'t':round(float(nw(wk(L-S))),2),'trades':int(n[k][0]),'mean':round(float(n[k][1]),2),'curve':month(v)}
r=pd.Series({k:c(lg(rnd[k]/5e4)) for k in rnd}); out['random']={'best':float(r.max()),'median':round(float(r.median()),1),'count':len(r)}
json.dump(out,open('/home/user/AIForTrading/swing_bot/state/league/past.json','w'),separators=(',',':')); b=out['bots']; print(len(b),out['random'],'t>1.5',{k:v['t'] for k,v in b.items() if v['t']>1.5})
