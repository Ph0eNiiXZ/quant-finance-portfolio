"""Each forecast as the swing signal in the vol-managed core (target 20%, cap 2x), monthly DCA with 0.16% broker costs."""
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), os.path.dirname(os.path.abspath(__file__))]
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # outputs are written next to this script

import sys, os, pickle; here=os.getcwd()
import numpy as np, pandas as pd
from data import px
from engine import simulate, panel, hold
F=pd.read_pickle("forecasts.pkl").drop(columns="target")
def synth(p,L,fee=0.0095,spread=0.005):
    r=p.pct_change().fillna(0); rf=(px("^IRX")/100).reindex(p.index).ffill().fillna(0.02)
    return (1+L*r-((L-1)*(rf+spread)+fee)/252).cumprod()
def rule(col,target=0.20,cap=2.0,core="QQQ",lev="QQQ2x"):
    s=F[col]
    def f(h):
        v=s.asof(h.index[-1]); e=cap if not (v>0) else min(cap,target/np.sqrt(v))
        return {core:1-(e-1),lev:e-1} if e>=1 else {core:e}
    return f
P=panel(["QQQ"])
P["QQQ2x"]=synth(px("QQQ"),2).reindex(P.index)
START="2000-04-01"
win=F.loc["2000-03":].dropna()
avg_e=lambda col,t: np.minimum(2,t/np.sqrt(win[col])).mean()
base_e=avg_e("hist21",0.20)
cache="strat_runs.pkl"; RES=pickle.load(open(cache,"rb")) if os.path.exists(cache) else {}
jobs={"QQQ buy and hold":hold("QQQ")}
for col in F.columns:
    jobs[f"{col}"]=rule(col)
    # same average exposure as the current 21-day rule (one scalar fitted with hindsight: diagnostic only)
    lo,hi=0.05,0.6
    for _ in range(40):
        m=(lo+hi)/2; lo,hi=(m,hi) if avg_e(col,m)<base_e else (lo,m)
    jobs[f"{col} matched"]=rule(col,target=m)
for n,f in jobs.items():
    if n in RES: continue
    x=simulate(P,f,START); RES[n]={k:x[k] for k in ("end","cagr","dd","worst_paid","tw","turn")}
    pickle.dump(RES,open(cache,"wb")); print("ran",n,flush=True)
