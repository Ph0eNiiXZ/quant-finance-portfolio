"""Monthly DCA test bench: any monthly rule -> DCA account, costs, drawdown, vs single-market buying.
A rule is f(P_hist: DataFrame of adj close up to decision day) -> dict ticker->weight (sum<=1, rest = cash at T-bill)."""
import pandas as pd,numpy as np
from data import px
C=0.0015*1.07
STATE={}
def panel(tks):
    P=pd.DataFrame({t:px(t) for t in tks}); return P[P.index>="1999-03-10"]
def simulate(P, rule, start, end=None, monthly=265.0):
    P=P.loc[:end] if end else P
    idx=P.loc[start:].index
    R=P.pct_change()
    rf=(px("^IRX")/100).reindex(P.index).ffill().fillna(0.02)/252
    me=set(pd.Series(idx).groupby(idx.to_period("M")).last().values)
    first=set(pd.Series(idx).groupby(idx.to_period("M")).first().values)
    w=pd.Series(dtype=float); pend=None; eq=0.0; inv=0.0; rows=[]; turn=0.0; tw=1.0; twp=[]
    for d in idx:
        if pend is not None:                       # trade the day after the decision
            allk=set(w.index)|set(pend.index)
            t=sum(abs(pend.get(k,0)-w.get(k,0)) for k in allk)
            eq*=1-t*C; tw*=1-t*C; turn+=t; w=pend; pend=None
        if len(w):
            r=float((w*R.loc[d,w.index].fillna(0)).sum())+(1-w.sum())*rf[d]
            eq*=1+r; tw*=1+r
            g=w*(1+R.loc[d,w.index].fillna(0)); tot=g.sum()+(1-w.sum())*(1+rf[d]); w=g/tot   # drift
        if d in first: eq+=monthly*(1-C); inv+=monthly
        if np.datetime64(d) in me:
            STATE["eq"],STATE["inv"],STATE["monthly"]=eq,inv,monthly
            x=rule(P.loc[:d]); pend=pd.Series({k:v for k,v in x.items() if v>1e-6},dtype=float)
        rows.append((eq,inv)); twp.append(tw)
    a=pd.DataFrame(rows,index=idx,columns=["eq","inv"]); tw=pd.Series(twp,index=idx)
    u=(a["eq"]/a["inv"]-1)[a["inv"]>monthly*12]
    yrs=len(idx)/252
    return dict(end=a["eq"].iloc[-1],cagr=tw.iloc[-1]**(1/yrs)-1,dd=(tw/tw.cummax()-1).min(),
                worst_paid=u.min(),under=(u<0).mean(),turn=turn/yrs,path=a,tw=tw)
# ---------- helpers
def ret(h,t,m):
    s=h[t].dropna(); n=m*21
    return s.iloc[-1]/s.iloc[-n-1]-1 if len(s)>n else np.nan
def blend(h,t,ms=(1,3,6,12)):
    v=[ret(h,t,m) for m in ms]; return np.nan if any(pd.isna(x) for x in v) else float(np.mean(v))
def above(h,t,m=10):
    s=h[t].dropna(); n=m*21
    return (s.iloc[-1]>s.iloc[-n:].mean()) if len(s)>=n else True
def vol(h,t,d=63):
    return h[t].dropna().pct_change().iloc[-d:].std()*252**.5
# ---------- rules
def hold(t): return lambda h:{t:1.0}
def best_def(h,defs,m=6):
    c={t:ret(h,t,m) for t in defs if t in h and not pd.isna(ret(h,t,m))}
    c={t:v for t,v in c.items() if v>0}
    return max(c,key=c.get) if c else None
def core_guard(core,defs=("IEF","GLD"),m=12,out=0.0):
    """core unless its m-month return is negative; then (1-out) of it goes to the best rising safe asset, else cash"""
    def f(h):
        r=ret(h,core,m)
        if pd.isna(r) or r>0: return {core:1.0}
        d=best_def(h,defs); w={core:out}
        if d: w[d]=1-out
        return w
    return f
def gem(risk=("QQQ","SPY","EFA","EEM"),defs=("IEF","GLD"),m=12,top=1):
    def f(h):
        c={t:ret(h,t,m) for t in risk if t in h}; c={t:v for t,v in c.items() if not pd.isna(v)}
        if not c: return {}
        best=sorted(c,key=c.get,reverse=True)[:top]; w={}
        for t in best:
            if c[t]>0: w[t]=w.get(t,0)+1/top
            else:
                d=best_def(h,defs)
                if d: w[d]=w.get(d,0)+1/top
        return w
    return f
def rot(uni,top=3,score=blend,guard=True,defs=("IEF","GLD"),core=None,core_w=0.0):
    def f(h):
        c={t:score(h,t) for t in uni if t in h}; c={t:v for t,v in c.items() if not pd.isna(v)}
        w={}
        if core: w[core]=core_w
        if not c: return w or {}
        best=sorted(c,key=c.get,reverse=True)[:top]; per=(1-core_w)/top
        for t in best:
            if (not guard) or c[t]>0: w[t]=w.get(t,0)+per
            else:
                d=best_def(h,defs)
                if d: w[d]=w.get(d,0)+per
        return w
    return f
def voltarget(core,target=0.20,cap=1.0):
    def f(h):
        v=vol(h,core); return {core:min(cap,target/v) if v>0 else cap}
    return f
def mix(*parts):
    """parts: (weight, rule)"""
    def f(h):
        w={}
        for a,r in parts:
            for k,v in r(h).items(): w[k]=w.get(k,0)+a*v
        return w
    return f
def report(name,x,base):
    return (f"{name:34} end {x['end']:>9,.0f} ({x['end']/base-1:+6.1%})  cagr {x['cagr']:6.1%}  maxDD {x['dd']:6.1%}  "
            f"worst vs paid {x['worst_paid']:6.1%}  underwater {x['under']:5.1%}  turnover {x['turn']:4.1f}x")

def when_big(rule, base, years=5):
    """use `rule` only once the account is worth more than `years` of contributions; before that use `base`"""
    def f(h):
        return rule(h) if STATE.get("eq",0) > years*12*STATE.get("monthly",1) else base(h)
    return f
