"""Asymmetric versions of the vol-managed core rule (target 20%, cap 2x): cut fast, re-lever slowly."""
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), os.path.dirname(os.path.abspath(__file__))]
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # outputs are written next to this script

import sys, os, pickle; here=os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd
from data import px
from engine import simulate, panel, hold, vol
def synth(p,L,fee=0.0095,spread=0.005):
    r=p.pct_change().fillna(0); rf=(px("^IRX")/100).reindex(p.index).ffill().fillna(0.02)
    return (1+L*r-((L-1)*(rf+spread)+fee)/252).cumprod()
T,CAP=0.20,2.0
def w(e,core,lev): return {core:1-(e-1),lev:e-1} if e>=1 else {core:e}
def make(kind,arg=None):
    """returns a factory so every run starts with fresh state"""
    def factory(core,lev):
        st={"e":None,"cool":0}
        def f(h):
            v21=vol(h,core,21)
            if kind=="base": e=min(CAP,T/max(v21,1e-6))
            elif kind=="maxvol":
                a,b=arg; e=min(CAP,T/max(vol(h,core,a),vol(h,core,b),1e-6))
            else:
                new=min(CAP,T/max(v21,1e-6)); prev=st["e"]
                if prev is None or new<=prev: e=new; st["cool"]=arg if (kind=="cool" and prev is not None and new<prev-0.05) else max(st["cool"]-1,0) if kind=="cool" else 0
                elif kind=="partial": e=prev+arg*(new-prev)
                elif kind=="cool":
                    if st["cool"]>0: e=prev; st["cool"]-=1
                    else: e=new
                elif kind=="step": e=min(new,prev+arg)
            st["e"]=e; return w(e,core,lev)
        return f
    return factory
V={"current (21d)":make("base"),
   "partial up 25%":make("partial",0.25),"partial up 50%":make("partial",0.5),"partial up 75%":make("partial",0.75),
   "step up max 0.25x/mo":make("step",0.25),"step up max 0.5x/mo":make("step",0.5),
   "max(10d,63d) vol":make("maxvol",(10,63)),"max(21d,63d) vol":make("maxvol",(21,63)),"max(21d,126d) vol":make("maxvol",(21,126)),"max(5d,21d) vol":make("maxvol",(5,21)),
   "cool-off 1 mo after cut":make("cool",1),"cool-off 2 mo after cut":make("cool",2)}
# QQQ 2000+
P=panel(["QQQ"]); P["QQQ2x"]=synth(px("QQQ"),2).reindex(P.index)
# NDX 1985+ (price index, no dividends; same for every rule)
n=px("^NDX"); PN=pd.DataFrame({"NDX":n,"NDX2x":synth(n,2)}).dropna()
out={}
for tag,PP,core,lev,start in (("QQQ 2000",P,"QQQ","QQQ2x","2000-04-01"),("NDX 1986",PN,"NDX","NDX2x","1986-01-01")):
    R_={"buy and hold":simulate(PP,hold(core),start)}
    for name,fac in V.items(): R_[name]=simulate(PP,fac(core,lev),start); print(tag,name,flush=True)
    out[tag]={k:{kk:x[kk] for kk in ("end","cagr","dd","worst_paid","under","turn","tw")} for k,x in R_.items()}
pickle.dump(out,open("runs.pkl","wb")); print("done")
