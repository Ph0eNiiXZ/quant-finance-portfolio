import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), os.path.dirname(os.path.abspath(__file__))]
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # outputs are written next to this script
QD = os.path.join(ROOT, ".cache", "qdata")
import os, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H=os.path.dirname(os.path.abspath(__file__)); L=pd.read_csv(os.path.join(H,"life_curve.csv"),index_col=0)
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True})
fig,ax=plt.subplots(figsize=(9,4.8),dpi=150)
ax.axhline(1,color="#a8a8a8",lw=1.5); ax.text(500,1.02,"same as QQQ",ha="right",color="#666",fontsize=9)
ax.plot(L.index,L["median"],color="#257de0",lw=2,label="typical (median) IPO")
ax.plot(L.index,L["mean"],color="#f47230",lw=2,label="average IPO (pulled up by a few big winners)")
for k,lab in [(126,"lockups end\n(~6 months)"),(252,"1 year")]: ax.axvline(k,color="#ddd",lw=1,ls="--"); ax.text(k+4,1.12,lab,fontsize=9,color="#666",va="top")
ax.set_xlabel("trading days after the first day"); ax.set_ylabel("value vs QQQ (1 = day-1 close)")
ax.set_title("651 US IPOs, 2008-2026: value relative to QQQ after buying at the day-1 close",fontsize=11,loc="left")
ax.grid(axis="y",color="#eee"); ax.legend(frameon=False,loc="lower left"); fig.tight_layout(); fig.savefig(os.path.join(H,"ipo_life_curve.png"))
