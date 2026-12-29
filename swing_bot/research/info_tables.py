"""DoltHub tables -> compact parquet files for the second protocol"""
import sys,time
import pandas as pd
D='../data/csv/'; t=time.time()
def est(name,cols):
    out=[]
    for c in pd.read_csv(D+name+'.csv',usecols=['date','act_symbol','period','period_end_date',*cols],dtype={'act_symbol':str,'period':'category'},keep_default_na=False,na_values=[''],chunksize=2_000_000):
        c=c[c.period.isin(['Current Year','Next Year','Current Quarter'])]; out.append(c)
    x=pd.concat(out,ignore_index=True); x['date']=pd.to_datetime(x.date); x['period_end_date']=pd.to_datetime(x.period_end_date,errors='coerce'); x['period']=x.period.astype(str); x=x.dropna(subset=['period_end_date','consensus']); x.to_parquet(f'../data/{name}.parquet'); print(name,len(x),x.date.nunique(),'dates',x.date.min().date(),x.date.max().date(),round(time.time()-t),'s',flush=True)
for n in sys.argv[1:]:
    if n=='eps_estimate': est(n,['consensus','recent','count'])
    elif n=='sales_estimate': est(n,['consensus'])
    elif n=='rank_score':
        x=pd.read_csv(D+n+'.csv',usecols=['date','act_symbol','rank'],dtype=str,keep_default_na=False); x['date']=pd.to_datetime(x.date); x['score']=x['rank'].map({'Strong Buy':2,'Buy':1,'Hold':0,'Sell':-1,'Strong Sell':-2}); x=x.dropna(subset=['score']).drop(columns='rank'); x.to_parquet('../data/rank_all.parquet'); print(n,len(x),x.date.nunique())
    elif n=='volatility_history':
        x=pd.read_csv(D+n+'.csv',keep_default_na=False,na_values=['']); print(x.columns.tolist()); x['date']=pd.to_datetime(x.date); x.to_parquet('../data/vol_hist.parquet'); print(n,len(x),x.date.nunique(),x.date.min(),x.date.max())
