"""What every bot of the league did in the simulation of 2019-2026, for its tab in the report.  python league_past.py  (after combo_rounds.py run A and run B)"""
import json,pickle,numpy as np,pandas as pd,trader_rounds as R
from bot import league as G
from rounds import nw
from bot import metrics as M
from bot.prices import fetch
O=[pickle.load(open(f'../data/combo_{k}.pkl','rb')) for k in 'AB']; n=O[0][1]|O[1][1]; rnd=pd.concat([pickle.load(open(f'../data/league_{p}.pkl','rb'))[0] for p in range(3)],axis=1); rnd=rnd[[k for k in rnd if k.startswith('random')]]; E=pd.concat([o[0] for o in O],axis=1)
spy=pd.Series(R.spyline(('2019-07-01','2026-12-28')),E.index); lg=lambda s:np.log(s).diff().fillna(np.log(s.iloc[0])); S=lg(spy); c=lambda x:round(float(100*(np.exp(x.sum()*252/len(x))-1)),1); wk=lambda x:x.groupby(np.arange(len(x))//5).sum().values
month=lambda v:[round(float(100*(x-1)),1) for x in v.groupby(v.index.to_period('M')).last()]; fall=lambda v:round(float(100*(v/v.cummax()-1).min())); out={'months':[str(m) for m in E.index.to_period('M').unique()],'spy':month(spy),'spy_year':[c(S),c(S[:'2022']),c(S['2023':])],'spy_fall':fall(spy),'bots':{}}
for k in G.strategies(E.columns): L=lg(E[k]/5e4); v=np.exp(L.cumsum()); out['bots'][k]={'year':[c(L),c(L[:'2022']),c(L['2023':])],'fall':fall(v),'t':round(float(nw(wk(L-S))),2),'trades':int(n[k][0]),'mean':round(float(n[k][1]),2),'curve':month(v)}
bills=fetch('^IRX','2019-06-25','2026-12-29')['close'].reindex(E.index,method='ffill').ffill().bfill(); SV=spy*5e4 if spy.iloc[0]<100 else spy
RISK=lambda v,start: {q:x for q,x in M.measures(v,SV,start,bills).items() if q!='days'}
for k in out['bots']: out['bots'][k]|=RISK(E[k],5e4)|M.trades(n[k][2])
out['spy_risk']=RISK(SV,5e4); print('SPY',out['spy_risk'],'bills mean %.2f'%bills.mean())
import trader_info as TI
_,e,tr=TI.go(({'short':'S2+best','medium':'M3+sum'},('2019-07-01','2026-12-28'),None)); y=pd.Series(e.sum(axis=1).values,E.index); L=lg(y/5e4); out['main']={'year':[c(L),c(L[:'2022']),c(L['2023':])],'curve':month(y/5e4),'trades':len(tr)}|RISK(y,5e4)|M.trades([q['return_pct'] for q in tr]); print('MAIN',{k:v for k,v in out['main'].items() if k!='curve'})
r=pd.Series({k:c(lg(rnd[k]/5e4)) for k in rnd}); out['random']={'best':float(r.max()),'median':round(float(r.median()),1),'count':len(r)}
json.dump(out,open('/home/user/AIForTrading/swing_bot/state/league/past.json','w'),separators=(',',':')); b=out['bots']; print(len(b),out['random'],'t>1.5',{k:v['t'] for k,v in b.items() if v['t']>1.5})
z=pd.DataFrame({k:{q:v[q] for q in('sharpe','sortino','vol','beta','calmar','fall','under','win','factor')}|{'year':v['year'][0]} for k,v in b.items()}).T.astype(float).sort_values('sharpe',ascending=False); print(z.head(15).to_string()); print(z.tail(5).to_string()); print('sharpe above SPY',(z.sharpe>out['spy_risk']['sharpe']).sum(),'shallower fall',(z.fall>out['spy_risk']['fall']).sum(),'median',z.median().round(2).to_dict())
R_={k:RISK(rnd[k],5e4)['sharpe'] for k in rnd}; out['random']['sharpe_best'],out['random']['sharpe_median']=float(max(R_.values())),float(np.median(list(R_.values()))); print(out['random']); json.dump(out,open('/home/user/AIForTrading/swing_bot/state/league/past.json','w'),separators=(',',':'))
