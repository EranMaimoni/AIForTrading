import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,pickle,small_rounds as m
from rounds import nw
f=m.f; O=pickle.load(open('../data/small_out.pkl','rb')); raw=pd.read_pickle('../data/small.pkl'); P=np.load('../data/panel_info.npz',allow_pickle=True); d=pd.DatetimeIndex(P['dates']); V=P['valid']; hair=P['hair']; c=np.where(V,P['c'],np.nan); c[c<=0]=np.nan; C=pd.DataFrame(c).ffill().values.copy(); J=C[1:]/C[:-1]; J=np.where(J>=4.75,J,1.); C[:-1]*=np.cumprod(J[::-1],0)[::-1]; last=np.where(V.any(0),len(V)-1-np.argmax(V[::-1],0),-1); spy=pd.Series(np.load('../data/info.npz',allow_pickle=True)['spy']).ffill().values; 
def cal(idx,cost=.01):
    """every quarter's group is bought once and held three years; the month's return is the average of the groups that are open"""
    g=f.loc[idx]; A={}
    for t,h in g.groupby('t'):
        b=t+1; e=b+m.sd.H; v=np.zeros(e-b+1)
        for j in h.j:
            x=C[b:e+1,j]/C[b,j]*(1-cost); L=last[j]-b
            if 0<=L<e-b and last[j]<len(d)-6: x[L+1:]=x[L]*(1-hair[j])*spy[b+L+1:e+1]/spy[b+L]
            v+=x
        A[t]=pd.Series(v/len(h),d[b:e+1]).pct_change()
    r=pd.DataFrame(A).mean(axis=1).dropna(); s=pd.Series(spy,d).pct_change().reindex(r.index); a=(1+r).resample('ME').prod(); z=(1+s).resample('ME').prod(); y=len(r)/252; x=(a-z).values; return '%.1f%% a year, SPY %.1f%%, difference t %.2f, worst fall %.0f%%'%(100*((1+r).prod()**(1/y)-1),100*((1+s).prod()**(1/y)-1),nw(x),100*((1+r).cumprod()/(1+r).cumprod().cummax()-1).min())
print('locked half as a portfolio, best 5% each quarter'); 
for k,i in O['locked'].items(): print(f'{k:28}',cal(i),'<-- chosen' if k==O['best'] else '')
print(f"{'everyone':28}",cal(m.lo.index))
w=raw[raw.mult>=5].sort_values('day').drop_duplicates('sym'); g=raw[raw.mult.notna()]
show=lambda h:dict(cap_M=h.cap.median()/1e6,losing=100*(h.op_raw<0).mean(),sales_growth=100*h.growth_raw.median(),below_high=100*(h.f_high.median()-1),below_200=100*(h.f_ma200<1).mean(),year=100*(h.f_mom12.median()-1),price=h.price.median(),later_fell_half=100*(h.trough<=.5).mean())
print('\nwinners before the rise against everyone\n',pd.DataFrame(dict(winners=show(w),everyone=show(g))).round(1).to_string()); print(len(w),'different companies; best:',[(a,str(b.date()),round(x,1)) for a,b,x in w.sort_values('mult',ascending=False)[['sym','day','mult']].head(30).values]); pk=g[g.peak>=5]; print('touched 5x on the way %.1f%%, still there after 3 years %.1f%%'%(100*len(pk)/len(g),100*(g.mult>=5).mean())); lowp=g[(g.f_high<.3)]; print('70%% below the high: %d cases, 5x %.1f%%, halved %.0f%%, median %.2f'%(len(lowp),100*(lowp.mult>=5).mean(),100*(lowp.mult<=.5).mean(),lowp.mult.median()))
now=f[f.day==f.day.max()].copy(); now['s']=O['score_now']['the published study']; now['r']=now.s.rank(ascending=False); h=raw.loc[now.sort_values('r').index[:40]].copy(); h['cap']/=1e6; h['off_high']=100*(h.f_high-1); h['op_assets']=100*h.f_op; h['fcf_y']=100*h.f_fcf; h['bp']=h.f_bp; h['g']=100*h.growth_raw; h['mdv']/=1e6; h['other']=[int(O['score_now'][O['best']].rank(ascending=False)[i]) for i in h.index]
print('\ntoday',f.day.max().date(),len(now),'companies\n',h[['sym','cap','price','mdv','g','op_assets','fcf_y','bp','off_high','other']].round(1).to_string(index=False)); h.to_pickle('../data/small_now.pkl')
print('chosen score, first 25 today:',now.assign(q=O['score_now'][O['best']]).sort_values('q',ascending=False).sym.head(25).tolist())
