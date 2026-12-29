"""Actively managed equity funds: whole line-ups of the large families, not a list of winners. Coverage and data faults only."""
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from yahoo import fetch
L={'Fidelity':'FCNTX FMAGX FDGRX FBGRX FLPSX FDVLX FGRIX FEQIX FEQTX FTRNX FDCAX FDSVX FFIDX FSLCX FMCSX FDEGX FOCPX FDFFX FVDFX FBALX FPURX FDGFX FCPGX FTQGX FEXPX FLCSX FSMVX FWWFX FDIVX FOSFX FIGRX FIVFX',
'T. Rowe Price':'PRGFX TRBCX PRFDX PRWCX PRNHX RPMGX PRSVX OTCFX PRGIX PRDGX TRVLX PRDMX PRDSX PRITX PRIDX PRWAX TRMCX PRGSX PRMSX PRASX',
'Vanguard active':'VWNDX VPMCX VMRGX VEXPX VWUSX VQNPX VHCOX VWELX VWNFX VASVX VSEQX VMGRX VHGEX VWIGX VTRIX VDIGX VEIPX',
'American Funds':'AGTHX AIVSX AWSHX ANCFX AMCPX AMRMX CWGIX ANWPX AEPGX NEWFX SMCWX ABALX AIBAX',
'Janus, Invesco, Putnam, MFS':'JANSX JAVLX JARTX JAGIX JAENX JAVTX JAWWX ACSTX CHCLX CSTGX PGRWX PVOYX PEYAX MIGFX MITTX MFEGX MEIAX MSFRX',
'Value houses':'DODGX DODBX DODFX LMVTX LMOPX OAKMX OAKLX OAKIX OAKBX LLPFX LLSCX LLINX SEQUX FAIRX CLMSX MUHLX TWEBX TBGVX THOAX WVALX HOTCX SGENX SGOVX FPACX FPPTX MUTHX TEDIX MERFX YACKX YAFFX ARTQX ARTMX ARTIX ARTSX CGMFX LOMCX CAMAX BRUFX GABAX GABGX GATEX',
'Growth houses':'BGRFX BPTRX BSCFX TWCUX TWCGX TWCVX TWHIX BEQGX BIGRX ACTWX NBSSX NBGNX NPRTX WBSNX WGROX WBIGX POLRX AKREX PRNHX BUFSX BUFGX BMCFX DREVX DGAGX DRTHX SCDGX SCQAX KDHAX MDDVX MALOX MDLOX FKGRX FRDPX TEPLX TEMFX TEMWX FKDNX OPPAX OPOCX OPTFX SHRAX SASPX SMRAX LRSCX LABFX LAVLX ALVGX APGAX CHTRX ALMRX AGRFX QUASX CABDX EVTMX PIODX PIOTX PAXWX DSEFX PRBLX MGRIX NICSX NYVTX RYPRX PENNX RYTRX RYSEX VALLX VALSX USAAX USCGX USNQX WPGTX WTMGX SSHFX HRTVX HLGEX HACAX HAINX MNEMX MGSEX EXEYX DFSVX DFLVX',
'Active ETFs':'ARKK ARKW ARKG ARKQ AVUV AVUS AVLV DFAC DFUS CGGR CGUS CGDV JEPI FBCG TCHP CCRV CAPE SYLD FFTY DIVO CWS QQH PTLC'}
seen={}
for f,s in L.items():
    for t in s.split(): seen.setdefault(t,f)
def g(s):
    try: return s,fetch(s,'1990-01-01','2026-12-29')[1]
    except Exception: return s,None
out={}; none=[]
with ThreadPoolExecutor(8) as p:
    for s,d in p.map(g,list(seen)):
        if d is None or len(d)<300: none.append(s)
        else: out[s]=d.adj[d.index<='2026-12-28']
P=pd.DataFrame(out); W=pd.read_pickle('../data/world.pkl'); P=P.reindex(W.index); P.to_pickle('../data/funds_raw.pkl')
print('asked',len(seen),'got',len(P.columns),'missing',none); a=P.notna()
print('funds with data on',{y:int(a.loc[str(y)].any().sum()) for y in(1992,1997,2006,2016,2026)},'ended before Dec 2026',[c for c in P if P[c].last_valid_index()<pd.Timestamp('2026-12-01')])
r=P.ffill(limit=5).pct_change(fill_method=None); x=r.sub(W.VFINX.pct_change(),axis=0); bad=x.stack(); bad=bad[bad.abs()>.06]; print('daily moves >6% away from the index:',len(bad),'by month',bad.groupby(bad.index.get_level_values(0).month).size().to_dict()); print(bad.groupby(level=1).size().sort_values(ascending=False).head(25).to_dict()); print(bad.sort_values().head(14).round(3).to_dict())
