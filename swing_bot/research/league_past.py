"""What every bot of the league did in the simulation of 2019-2026, for its tab in the report.  python league_past.py"""
import json,pickle,numpy as np,pandas as pd,ideas_rounds as I
from ideas_rounds import R,G,play,ALL
from rounds import nw
if __name__=='__main__':
    e,tr=pickle.load(open('../data/ideas_out.pkl','rb')); n,t2=play(['newcomers']); e['newcomers']=n['newcomers']; tr=[q for q in tr if q['book']!='newcomers']+t2; pickle.dump((e,tr),open('../data/ideas_out.pkl','wb')); tr=pd.DataFrame(tr)
    Q=[pickle.load(open(f'../data/league_{p}.pkl','rb')) for p in range(3)]; old=pd.concat([q[0] for q in Q],axis=1); n={k:v for q in Q for k,v in q[1].items()}; n|={k:(int((tr.book==k).sum()),float(tr[tr.book==k].return_pct.mean())) for k in e}; E=pd.concat([old,e],axis=1); spy=pd.Series(R.spyline(ALL),E.index); lg=lambda s:np.log(s).diff().fillna(np.log(s.iloc[0])); S=lg(spy); c=lambda x:round(float(100*(np.exp(x.sum()*252/len(x))-1)),1); wk=lambda x:x.groupby(np.arange(len(x))//5).sum().values
    month=lambda v:[round(float(100*(x-1)),1) for x in v.groupby(v.index.to_period('M')).last()]; fall=lambda v:round(float(100*(v/v.cummax()-1).min())); out={'months':[str(m) for m in E.index.to_period('M').unique()],'spy':month(spy),'spy_year':[c(S),c(S[:'2022']),c(S['2023':])],'spy_fall':fall(spy),'bots':{}}
    for k in G.strategies(E.columns):
        L=lg(E[k]/5e4); v=np.exp(L.cumsum()); out['bots'][k]={'year':[c(L),c(L[:'2022']),c(L['2023':])],'fall':fall(v),'t':round(float(nw(wk(L-S))),2),'trades':n[k][0],'mean':round(n[k][1],2),'curve':month(v)}
    r=pd.Series({k:c(lg(E[k]/5e4)) for k in E if k.startswith('random')}); out['random']={'best':float(r.max()),'median':float(r.median()),'count':len(r)}
    json.dump(out,open('/home/user/AIForTrading/swing_bot/state/league/past.json','w'),separators=(',',':')); b=out['bots']; print(len(b),out['random'],out['spy_year'],'beat SPY',sum(v['year'][0]>out['spy_year'][0] for v in b.values()),'in both halves',[k for k,v in b.items() if v['year'][1]>out['spy_year'][1] and v['year'][2]>out['spy_year'][2]]); print('t>=2',{k:v['t'] for k,v in b.items() if v['t']>=1.8}); print({k:b[k]['year'] for k in I.N.PLANS|I.N.SCORES})
