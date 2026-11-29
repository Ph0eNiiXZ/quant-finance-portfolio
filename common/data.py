import requests,pandas as pd,numpy as np,os,pickle
ses=requests.Session(); ses.headers["User-Agent"]="Mozilla/5.0"
def px(t):
    _c=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..",".cache","prices"); os.makedirs(_c,exist_ok=True)
    f=os.path.join(_c,f"{t.replace('^','_')}.pkl")
    if os.path.exists(f): return pd.read_pickle(f)
    for _ in range(4):
        try:
            r=ses.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}",params={"period1":0,"period2":1900000000,"interval":"1d"},timeout=30).json()["chart"]["result"][0]
            a=r["indicators"].get("adjclose",[{}])[0].get("adjclose") or r["indicators"]["quote"][0]["close"]
            s=pd.Series(a,index=pd.to_datetime(r["timestamp"],unit="s").normalize()).dropna(); s=s[~s.index.duplicated()]
            s.to_pickle(f); return s
        except Exception as e: err=e
    print("fail",t,err)
if __name__=="__main__":
    for t in ["QQQ","SPY","^IRX","EFA","EEM","EWJ","IWM","^NDX","^GSPC","^N225","VTI","XLK","GLD","TLT","IEF"]:
        s=px(t); print(t, None if s is None else (s.index[0].date(), s.index[-1].date(), len(s), round(s.iloc[-1],2)))
