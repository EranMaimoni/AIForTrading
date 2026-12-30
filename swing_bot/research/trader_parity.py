"""Do the live prices give the same measurements as the research panel on its last day?"""
import sys,pickle,numpy as np,pandas as pd
sys.path.insert(0,'/home/user/AIForTrading/swing_bot'); from bot import trader as T; from bot.prices import load_panel
P=np.load('../data/panel_info.npz',allow_pickle=True); X=pickle.load(open('../data/trader_x.pkl','rb')); t=max(X); x=X[t][0]; x.index=[str(P['syms'][k]) for k in x.index]; print(P['dates'][t])
x=x.sort_values('money',ascending=False); live=[s for s in pd.read_csv('/home/user/AIForTrading/swing_bot/state/trader/liquid.csv',keep_default_na=False).symbol if s in x.index][:400]
p,spy,bad=load_panel(live,'2025-09-20',str(P['dates'][t])[:10],8); y=T.picture(p); print('stocks',len(y),'failed',len(bad))
for k in('price','atr','rsi2','week','quarter','over200','peak','year','volume10','money'): a,b=y[k].astype(float),x[k].reindex(y.index).astype(float); print(f'{k:9} within 1%: {100*((a/b-1).abs()<.01).mean():.0f}%  correlation {a.corr(b):.4f}')
for n in('S2','M3'): a=list(T.choose(n,y,None).index[:15]); b=list(T.choose(n,x.reindex(y.index),None).index[:15]); print(n,'same among the best 15:',len(set(a)&set(b)))
