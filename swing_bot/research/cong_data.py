import json,sys,glob,os,numpy as np,pandas as pd
D='/home/user/capitoltrades/capitol-stock-watch-open-data'; R=[]
for f in sorted(glob.glob(D+'/data/filer/*.json')): R+=[{k:r.get(k) for k in('filer_id','ticker','filing_date','transaction_date','transaction_type','asset_type','amount_range_low','asset_name')} for r in json.load(open(f))['trades']]
T=pd.DataFrame(R); print(T.transaction_type.str.lower().value_counts().head(12).to_dict()); print(T.asset_type.value_counts().head(12).to_dict())
T=T[T.filer_id.str.startswith(('house_','senate_'))]; T['f']=pd.to_datetime(T.filing_date,errors='coerce'); T['t']=pd.to_datetime(T.transaction_date,errors='coerce'); B=T[T.transaction_type.str.lower().str.startswith('purchase')&T.ticker.notna()].copy(); B['tick']=B.ticker.str.strip().str.upper().str.replace('/','.').str.replace('-','.')
P=np.load('../data/panel_info.npz',allow_pickle=True); syms=P['syms']; COL=json.load(open('../data/columns.json')); V=P['valid']; d=pd.DatetimeIndex(P['dates']); print('syms sample',syms[:5],syms[-5:],[s for s in COL if s.startswith('BRK')],len(COL)); C={k.replace('-','.'):v for k,v in COL.items()}; pos={x:i for i,x in enumerate(syms)}
def col(t,day):
    k=d.searchsorted(day,side='right')
    if k>=len(d): return -1
    return next((pos[x] for x in C.get(t,()) if x in pos and V[k,pos[x]]),-1)
B=B[(B.f>='2016-11-15')&(B.f>=B.t)&(B.f<='2026-12-31')]; B['col']=[col(a,b) for a,b in zip(B.tick,B.f)]; n=len(B); B=B.drop_duplicates(['filer_id','tick','f']); print('purchases',n,'distinct picks',len(B),'with a price %.0f%%'%(100*(B.col>=0).mean()),'members',B.filer_id.nunique(),'median delay',(B.f-B.t).dt.days.median()); print('missing tickers',B[B.col<0].tick.value_counts().head(25).to_dict())
G=B[B.col>=0]; print(G.groupby(G.f.dt.year).agg(picks=('tick','size'),members=('filer_id','nunique')).T.to_string()); print('picks per member',G.filer_id.value_counts().describe().round(0).to_dict()); print(G.filer_id.value_counts().head(8).to_dict()); G[['filer_id','tick','f','t','col']].to_pickle('../data/cong.pkl')
s=json.load(open(D+'/data/superinvestor_13f.json')); print('13F',type(s),str(s)[:700])
