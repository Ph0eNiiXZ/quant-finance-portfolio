"""ETF trend sleeve beside the vol-managed core. Long-only, monthly, 0.16% broker costs, 265 USD/month DCA."""
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), os.path.dirname(os.path.abspath(__file__))]
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # outputs are written next to this script

import sys, os, pickle; here=os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd
from data import px
from engine import simulate, panel, hold, mix, ret, blend, vol
def synth(p,L,fee=0.0095,spread=0.005):
    r=p.pct_change().fillna(0); rf=(px("^IRX")/100).reindex(p.index).ffill().fillna(0.02)
    return (1+L*r-((L-1)*(rf+spread)+fee)/252).cumprod()
def volman(target=0.20,cap=2.0,d=21):
    def f(h):
        e=min(cap,target/max(vol(h,"QQQ",d),1e-6))
        return {"QQQ":1-(e-1),"QQQ2x":e-1} if e>=1 else {"QQQ":e}
    return f
U={"U5":["SPY","EFA","IEF","GLD","DBC"],"U8":["SPY","EFA","EEM","VNQ","IEF","TLT","GLD","DBC"]}
def sig(kind,h,t):
    if kind=="12m": v=ret(h,t,12); return None if pd.isna(v) else v>0
    if kind=="blend": v=blend(h,t); return None if pd.isna(v) else v>0
    s=h[t].dropna(); n=210
    return None if len(s)<n else s.iloc[-1]>s.iloc[-n:].mean()
def trend(uni,kind,weight):
    def f(h):
        tk=[t for t in U[uni] if sig(kind,h,t) is not None]
        if not tk: return {}
        if weight=="ew": w={t:1/len(tk) for t in tk}
        else:
            iv={t:1/max(vol(h,t,63),1e-4) for t in tk}; s=sum(iv.values()); w={t:v/s for t,v in iv.items()}
        return {t:x for t,x in w.items() if sig(kind,h,t)}          # signal off -> that slice sits in T-bills
    return f
P=panel(["QQQ","SPY","EFA","EEM","VNQ","IEF","TLT","GLD","DBC","DBMF"])
P["QQQ2x"]=synth(px("QQQ"),2).reindex(P.index)
START="2007-06-01"
jobs={"QQQ buy and hold":hold("QQQ"),"SPY buy and hold":hold("SPY"),"Core alone":volman()}
for uni in U:
    for kind in ("12m","blend","10mMA"):
        for wt in ("ew","iv"):
            n=f"trend {uni} {kind} {wt}"; jobs[n+" (alone)"]=trend(uni,kind,wt)
            for sz in (0.1,0.2,0.3): jobs[f"core {int(100-sz*100)} + {n} {int(sz*100)}"]=mix((1-sz,volman()),(sz,trend(uni,kind,wt)))
cache="runs.pkl"; RES=pickle.load(open(cache,"rb")) if os.path.exists(cache) else {}
for n,f in jobs.items():
    if n in RES: continue
    x=simulate(P,f,START); RES[n]={k:x[k] for k in ("end","cagr","dd","worst_paid","under","turn","tw")}
    pickle.dump(RES,open(cache,"wb")); print("ran",n,flush=True)
# DBMF reality check (real managed-futures ETF, from 2020)
j2={"QQQ buy and hold":hold("QQQ"),"Core alone":volman(),"core 80 + DBMF 20":mix((0.8,volman()),(0.2,hold("DBMF"))),
    "core 80 + trend U8 12m iv 20":mix((0.8,volman()),(0.2,trend("U8","12m","iv"))),"DBMF alone":hold("DBMF"),"trend U8 12m iv alone":trend("U8","12m","iv")}
R2={n:{k:v for k,v in simulate(P,f,"2019-07-01").items() if k in ("end","cagr","dd","tw")} for n,f in j2.items()}
pickle.dump(R2,open("runs_dbmf.pkl","wb")); print("done")
