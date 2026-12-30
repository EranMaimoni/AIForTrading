import warnings; warnings.filterwarnings('ignore')
import json,urllib.request,pickle,pandas as pd,os
from concurrent.futures import ThreadPoolExecutor
raw=pd.read_pickle('../data/small.pkl'); n=raw[raw.day==raw.day.max()]; s=pickle.load(open('../data/small_out.pkl','rb'))['score_now']['the published study'].sort_values(ascending=False); k=n.loc[s.index[:int(.05*len(n)+.5)]]
def g(x):
    try: m=json.load(urllib.request.urlopen(urllib.request.Request(f'https://query1.finance.yahoo.com/v8/finance/chart/{x}?range=5d&interval=1d',headers={'User-Agent':'Mozilla/5.0'}),timeout=20))['chart']['result'][0]; return m['meta'].get('longName') or m['meta'].get('shortName'),[round(v,2) for v in m['indicators']['quote'][0]['close'] if v][-3:],m['timestamp'][-1]
    except Exception as e: return str(e)[:40],[],0
R=list(ThreadPoolExecutor(5).map(g,k.sym)); out=[]
for (i,r),q in zip(k.iterrows(),R):
    near=min((abs(v/r.price-1) for v in q[1]),default=9); out.append(dict(symbol=r.sym,name=q[0],decided=str(r.day.date()),rank=len(out)+1)); print(len(out),r.sym,'|',q[0],'|',round(r.price,2),q[1],round(r.cap/1e6),'' if near<.08 else '<-- CHECK')
os.makedirs('/home/user/AIForTrading/swing_bot/state/small',exist_ok=True); pd.DataFrame(out).to_csv('/home/user/AIForTrading/swing_bot/state/small/2026-12-28.csv',index=False)
