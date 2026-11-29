"""Project 7, step 1: moonshot labels + extra daily price/volume features on the project-6 panel.
Label: from a month-end close, the stock's highest close in the next 126 trading days is >= 2x (doubles within 6 months).
Also: doubles within 12 months (252 days), and crash = falls 50% at some point in the next 126 days."""
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), os.path.dirname(os.path.abspath(__file__))]
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # outputs are written next to this script
QD = os.path.join(ROOT, ".cache", "qdata")
import os, warnings, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); PX=os.path.join(QD,"px")
warnings.filterwarnings("ignore")
P=pd.read_parquet(os.path.join(H,"..","06_ml_ranker","data","panel.parquet"))
P["month"]=pd.to_datetime(P.month)

def one(t):
    f=f"{PX}/{t}.parquet"
    if not os.path.exists(f): return None
    d=pd.read_parquet(f)
    if len(d)<300: return None
    a=d.adj.astype(float); v=d.v.astype(float).fillna(0); r=a.pct_change()
    n=len(a); A=a.values
    def fmax(h):
        s=pd.Series(A[::-1]).rolling(h,min_periods=1).max().values[::-1]   # max of a[i..i+h-1]
        out=np.full(n,np.nan); out[:-1]=s[1:]                               # max over next h days
        out[n-h:]=np.nan; return out
    def fmin(h):
        s=pd.Series(A[::-1]).rolling(h,min_periods=1).min().values[::-1]
        out=np.full(n,np.nan); out[:-1]=s[1:]; out[n-h:]=np.nan; return out
    f=pd.DataFrame(index=a.index)
    f["up6"]=fmax(126)/A; f["up12"]=fmax(252)/A; f["up36"]=fmax(756)/A; f["up60"]=fmax(1260)/A; f["dn6"]=fmin(126)/A
    f["fwd36"]=pd.Series(A).shift(-756).values/A
    f["fwd6"]=pd.Series(A).shift(-126).values/A
    f["dist52"]=a/a.rolling(252,min_periods=120).max()
    f["dist52lo"]=a/a.rolling(252,min_periods=120).min()
    f["vsurge"]=v.rolling(21).mean()/(v.rolling(126).mean()+1)
    f["ret5"]=a/a.shift(5)-1
    f["vol21"]=r.rolling(21).std()*np.sqrt(252)
    f["big10"]=(r>0.10).rolling(126).sum()
    f["skew126"]=r.rolling(126).skew()
    f["age"]=np.arange(n)/252.0
    m=f.resample("ME").last(); m["ticker"]=t
    return m.reset_index(names="month")

if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex: parts=[x for x in ex.map(one,P.ticker.unique(),chunksize=20) if x is not None]
    F=pd.concat(parts)
    D=P.merge(F,on=["ticker","month"],how="left")
    D.to_parquet(os.path.join(H,"data_moon.parquet"))
    lab=D.dropna(subset=["up6"])
    print(D.shape, "labelled rows", len(lab))
    print("base rate doubles in 6m: %.3f, 12m: %.3f, halves in 6m: %.3f"%((lab.up6>=2).mean(),(D.dropna(subset=['up12']).up12>=2).mean(),(lab.dn6<=0.5).mean()))
    for c,k in [("up36",10),("up60",10),("up36",5)]:
        x=D.dropna(subset=[c]); print(c,k,"x rate %.4f"%((x[c]>=k).mean()), "stocks ever:",x[x[c]>=k].ticker.nunique(),"of",x.ticker.nunique())
    print(lab.groupby(lab.month.dt.year).apply(lambda g:(g.up6>=2).mean()).round(3).to_string())
