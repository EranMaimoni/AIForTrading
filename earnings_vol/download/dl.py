import json,time,hashlib,os,urllib.parse,urllib.request as U
def q(db,s,tries=5):
    f='data/'+hashlib.md5((db+s).encode()).hexdigest()+'.json'
    if os.path.exists(f): return json.load(open(f))
    for i in range(tries):
        try:
            d=json.load(U.urlopen(U.Request(f"https://www.dolthub.com/api/v1alpha1/post-no-preference/{db}/master?q="+urllib.parse.quote(s),headers={'User-Agent':'research-script'}),timeout=70))
            if d['query_execution_status']=='Success':
                json.dump(d['rows'],open(f,'w'));return d['rows']
            err=d['query_execution_status']+d['query_execution_message'][:80]
            if d['query_execution_status']=='RowLimit': raise SystemExit('ROWLIMIT '+s[:200])
        except Exception as e: err=repr(e)[:100]
        print('retry',i,err,s[:60],flush=True);time.sleep(3*(i+1))
    return None
