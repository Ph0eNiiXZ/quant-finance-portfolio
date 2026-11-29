"""Honesty audit of the volatility-managed Nasdaq strategy (swing-managed QQQ/QLD, target 20%, cap 2x, 21-day swings)."""
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), os.path.dirname(os.path.abspath(__file__))]
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # outputs are written next to this script

import sys, os, pickle
import numpy as np, pandas as pd
from data import px
from engine import simulate, panel, hold, core_guard, gem, voltarget, vol
import honesty_kit as hk
def synth(base,L,fee=0.0095,spread=0.005):
    p=px(base); r=p.pct_change().fillna(0)
    rf=(px("^IRX")/100).reindex(p.index).ffill().fillna(0.02)
    return (1+L*r-((L-1)*(rf+spread)+fee)/252).cumprod()
def volman(core="QQQ", lev="QQQ2x", target=0.20, cap=2.0, d=21):
    def f(h):
        e=min(cap,target/max(vol(h,core,d),1e-6))
        return {core:1.0-(e-1),lev:e-1} if e>=1 else {core:e}
    return f
def ma_lev(core="QQQ", lev="QQQ2x", days=200):
    def f(h):
        s=h[core].dropna()
        return {lev:1.0} if len(s)<days or s.iloc[-1]>s.iloc[-days:].mean() else {}
    return f
P=panel(["QQQ","SPY","IEF","GLD"])
for L in (2,3): P[f"QQQ{L}x"]=synth("QQQ",L).reindex(P.index)
START="2000-04-01"
RULES={"QQQ buy and hold":hold("QQQ"),"SPY":hold("SPY"),"QQQ2x always":hold("QQQ2x"),
       "2x above 200d":ma_lev(),"QQQ half brake":core_guard("QQQ",out=0.5),"QQQ full brake":core_guard("QQQ"),
       "QQQ/SPY momentum":gem(risk=("QQQ","SPY")),"QQQ voltarget 20 no lev":voltarget("QQQ",0.20)}
for t in (0.15,0.18,0.20,0.22,0.25,0.30):
    for d in (10,21,42,63):
        for cap in (1.5,2.0):
            RULES[f"swing t{int(t*100)} d{d} cap{cap}"]=volman(target=t,d=d,cap=cap)
cache="core_runs.pkl"
RES=pickle.load(open(cache,"rb")) if os.path.exists(cache) else {}
for n,f in RULES.items():
    if n in RES: continue
    x=simulate(P,f,START); RES[n]={k:x[k] for k in ("end","cagr","dd","tw","path")}
    pickle.dump(RES,open(cache,"wb")); print("ran",n,flush=True)
rf_m=((px("^IRX")/100).reindex(P.index).ffill().fillna(0.02)/252+1).resample("ME").prod()-1
M=pd.DataFrame({n:x["tw"].resample("ME").last().pct_change() for n,x in RES.items()}).iloc[1:-1]
X=M.sub(rf_m.reindex(M.index),axis=0)
pick="swing t20 d21 cap2.0"
swing=[c for c in X if c.startswith("swing")]
print("\n######## The strategy vs QQQ, all variants tried counted")
o=hk.report("Vol-managed core (target 20%, 21d, cap 2x)",X[pick],X["QQQ buy and hold"],M=X)
print("\n######## Same, but only the 48 swing variants count as trials")
o2=hk.report("Vol-managed core, swing family only",X[pick],X["QQQ buy and hold"],M=X[swing])
print("\n######## DCA end values (the standing rule), 265 USD/month from",START)
q=RES["QQQ buy and hold"]["end"]
tab=pd.DataFrame({n:dict(end=x["end"],vs_QQQ=x["end"]/q-1,cagr=x["cagr"],maxDD=x["dd"],sharpe=hk.sharpe(X[n])) for n,x in RES.items()}).T.sort_values("end",ascending=False)
print(tab.round(3).to_string())
tab.to_csv("core_variants.csv")
# robustness: how many swing variants beat QQQ DCA, and by sub-period
print("\nSwing variants beating QQQ DCA end value: %d of %d"%((tab.loc[swing,"vs_QQQ"]>0).sum(),len(swing)))
for a,b in (("2000","2007"),("2008","2015"),("2016","2026")):
    s=X.loc[a:b]; print(f"{a}-{b}: core Sharpe {hk.sharpe(s[pick]):.2f} vs QQQ {hk.sharpe(s['QQQ buy and hold']):.2f}; "
                        f"swing variants beating QQQ Sharpe: {(s[swing].apply(hk.sharpe)>hk.sharpe(s['QQQ buy and hold'])).mean():.0%}")
pickle.dump(dict(o=o,o2=o2),open("core_report.pkl","wb"))
