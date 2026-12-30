"""Protocol 11: excellent company + near the 200-week average + oversold oscillator turning up."""
import sys,itertools,numpy as np,pandas as pd,slow_rounds as s
from rounds import nw
D=s.D; T,N=s.RET.shape; d=s.d; L=np.load('../data/panel95.npz',allow_pickle=True); ld=pd.DatetimeIndex(L['dates']); pos={x:k for k,x in enumerate(L['syms'])}
def history():
    """panel closes with the older panel spliced in front, scaled at the first common day"""
    k0=np.searchsorted(ld,d[0]); f=max(0,k0-1000); old=np.full((k0-f,N),np.nan,np.float32); C=np.where(s.V,s.P['c'],np.nan)
    first=np.where(s.V.any(0),np.argmax(s.V,0),-1)
    for j,x in enumerate(s.P['syms']):
        k=pos.get(x)
        if k is not None and 0<=first[j]<5 and LV[k0+first[j],k]: v=L95[f:k0,k].astype(np.float64); v[~LV[f:k0,k]]=np.nan; old[:,j]=v*C[first[j],j]/L95[k0+first[j],k]
    return np.vstack([old,C]).astype(np.float64),k0-f
def rsi(c,n=14):
    x=np.diff(c,axis=0,prepend=c[:1]); u=pd.DataFrame(np.clip(x,0,None)).ewm(alpha=1/n,adjust=False,min_periods=n+1).mean().values; v=pd.DataFrame(np.clip(-x,0,None)).ewm(alpha=1/n,adjust=False,min_periods=n+1).mean().values; return 100*u/(u+v+1e-12)
def weekly_rows(dates): p=(dates-pd.Timedelta(days=2)).to_period('W-SUN'); k=np.flatnonzero(np.r_[p[1:]!=p[:-1],True]); return k
def signals(H,dates,rows):
    """near and turn tables [week x stock] at the given rows of H"""
    F=pd.DataFrame(H).ffill(limit=10); dr=rsi(F.values); n=pd.DataFrame(H).notna().rolling(1000,min_periods=1).sum(); avg=F.rolling(1000,min_periods=740).mean(); near=(F.values[rows]<=1.05*avg.values[rows]); wr=rsi(F.values[rows]); up=lambda z,x:np.vstack([np.zeros((1,z.shape[1]),bool),(z[1:]>=x)&(z[:-1]<x)]); dcross=pd.DataFrame(up(dr,30)).rolling(5,min_periods=1).max().values[rows]>0
    return near,{'weekly 30':up(wr,30),'weekly 40':up(wr,40),'daily 30':dcross},np.isfinite(avg.values[rows])
def port(ev,rows,hold,RET,last,hair,cost):
    """equal weight over everything bought in the last `hold` weeks; ev = list of arrays of columns per week"""
    n=len(RET); r=np.full(n,np.nan); size=np.zeros(len(rows)); w0=None
    for q,t in enumerate(rows):
        a=t+2; b=min(n,(rows[q+1]+2) if q+1<len(rows) else n); act=np.unique(np.concatenate([np.zeros(0,int),*ev[max(0,q-hold+1):q+1]])).astype(int); act=act[last[act]>=t]; size[q]=len(act)
        if not len(act) or a>=n: w0=None if not len(act) else w0; continue
        g=RET[a:b][:,act].copy()
        for z,j in enumerate(act):
            if a-1<=last[j]<b-1 and last[j]<n-6: g[last[j]+1-a,z]=-hair[j]; g[last[j]+2-a:,z]=0
        v=np.cumprod(1+g,0); m=np.r_[1,v.mean(1)]; x=m[1:]/m[:-1]-1; tg=np.zeros(RET.shape[1]); tg[act]=1/len(act); x[0]-=(np.abs(tg-(w0 if w0 is not None else 0))*cost).sum(); r[a:b]=x; w0=np.zeros(RET.shape[1]); w0[act]=v[-1]/v[-1].sum()
    return r,size
def ex(x,y,dates,a,b): m=(dates>=a)&(dates<=b); e=np.where(np.isnan(x[m]),0,np.log1p(np.nan_to_num(x[m]))-np.log1p(y[m])); return pd.Series(e).groupby(np.arange(m.sum())//5).sum().values
L95=L['c']; LV=L['valid']
if __name__=='__main__':
    H,off=history(); wk=s.wk; rows=D.rows[wk]; allr=np.unique(np.r_[weekly_rows(d[:rows[0]])[:-1]+off,rows+off]); near,turn,have=signals(H,None,allr); at=np.searchsorted(allr,rows+off); Q=s.Z['quality']; ep=s.Z['ep']; cost=np.full(N,.0015); EV={}; ok=0; nn=0
    for q,w in enumerate(wk):
        r=np.arange(D.start[w],D.start[w+1]); i=D.i[r]; qs=pd.Series(Q[r]).rank(pct=True).values; E=(qs>.7)&(ep[r]>0); A=at[q]; ok+=have[A,i].sum(); nn+=len(i); c=dict(E=E,N=near[A,i]); cost[i]=D.cost[r]
        for n,t in turn.items(): c[n]=t[A,i]
        for n in turn:
            for k,m in ((n,c['E']&c['N']&c[n]),('E+'+n,c['E']&c[n]),('N+'+n,c['N']&c[n]),('only '+n,c[n])): EV.setdefault(k,[]).append(i[m])
        for k,m in (('E',E),('N',c['N']),('E+N',E&c['N'])): EV.setdefault(k,[]).append(i[m])
    print('stocks with a 200-week average: %.0f%%'%(100*ok/nn)); avg=s.base(); O={}; ST=s.ST
    for k,ev in EV.items():
        for h in ((26,52) if k in turn else (26,)): O[f'{k}, {h}w']=(*port(ev,rows,h,s.RET,s.LAST,s.hair,cost),sum(map(len,ev)))
    main=[f'{k}, {h}w' for k in turn for h in(26,52)]; tab={}
    for k,(x,size,n) in O.items():
        e=ex(x,avg,d,s.A0,s.B0); f=ex(x,s.SPY,d,s.A0,s.B0); y=np.where(np.isnan(x),s.SPY,x); tab[k]=[n,int(np.median(size)),'%.1f/%.0f'%s.perf(y,s.A0,s.B0),*[f'{5200*ex(x,avg,d,*ST[q]).mean():+.1f}' for q in ST],f'{5200*e.mean():+.1f}',round(nw(e),2),f'{5200*f.mean():+.1f}',round(nw(f),2)]
    tab['SPY']=['','','%.1f/%.0f'%s.perf(s.SPY,s.A0,s.B0)]+['']*7; print(pd.DataFrame(tab,index=['buys','held','CAGR/DD (idle=SPY)','-avg 7/19-21','22-23','24-26','-avg','t','-SPY','t ']).T.to_string()); le,lf=[],[]
    for q in(2,3):
        v=max(main,key=lambda k:nw(ex(O[k][0],avg,d,ST[1][0],ST[q-1][1]))); le.append(ex(O[v][0],avg,d,*ST[q])); lf.append(ex(O[v][0],s.SPY,d,*ST[q])); print('stage',q,'locked',v,'-avg %+.1f, -SPY %+.1f'%(5200*le[-1].mean(),5200*lf[-1].mean()))
    e,f=np.concatenate(le),np.concatenate(lf); print('VERDICT minus average %+.1f t %.2f, minus SPY %+.1f t %.2f'%(5200*e.mean(),nw(e),5200*f.mean(),nw(f)))
