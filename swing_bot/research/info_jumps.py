"""One-day moves beyond -45% / +80% of stocks while they were inside the weekly universe, with volume and any table entry: which of them are data errors?"""
import numpy as np,pandas as pd
z=np.load('../data/panel_info.npz',allow_pickle=True); q=np.load('../data/info.npz',allow_pickle=True); syms=z['syms']; dates=pd.DatetimeIndex(z['dates']); C,O,V,dv,R=(z[k] for k in ('c','o','valid','dv','raw')); rows=q['rows']; cur=int(z['current']); T=len(dates)
inU=np.zeros((T,len(syms)),bool); nx=np.r_[rows[1:],T-1]
for w,i in zip(q['w'],q['i']): inU[rows[w]+1:min(T,nx[w]+21),i]=True
F=pd.DataFrame(C).ffill(limit=10).values
with np.errstate(all='ignore'): r=C[1:]/F[:-1]
t,j=np.nonzero(inU[1:]&V[1:]&((r<0.55)|(r>1.8))); med=pd.DataFrame(dv).rolling(21,min_periods=5).median().values
sp=pd.read_csv('../data/full_splits.csv',keep_default_na=False); sp['d']=pd.to_datetime(sp.ex_date.astype(str).str[:10])
out=[]
for a,b in zip(t,j):
    v=dv[a+1,b]/max(med[a,b],1); s=syms[b].split('~')[0].replace('.old',''); k=sp[(sp.sym==s)&((sp.d-dates[a+1]).abs().dt.days<=6)]; out.append((syms[b],'now' if b<cur else 'gone',str(dates[a+1].date()),round(float(r[a,b]),2),round(float(R[a+1,b]),1),round(float(v),1),'split!' if len(k) else ''))
d=pd.DataFrame(out,columns=['sym','kind','date','move','price','vol x normal','split near']); print(len(d)); odd=d[(d['vol x normal']<4)|(d['split near']!='')]; print('unusually calm volume for such a move, or a split nearby:'); print(odd.to_string())
