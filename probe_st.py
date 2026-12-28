import numpy as np,pandas as pd
from collector import fchart
from indicators import true_range,rma
def st(h,l,c,n=20,k=3,sma=False,src=None):
    tr=true_range(h,l,c);a=pd.Series(tr).rolling(n).mean().to_numpy() if sma else rma(tr,n);s=(h+l)/2 if src is None else src
    U=np.full(len(c),np.nan);D=U.copy();T=np.ones(len(c),int)
    for i in range(len(c)):
        if np.isnan(a[i]): continue
        u,d=s[i]-k*a[i],s[i]+k*a[i]
        if i and not np.isnan(U[i-1]):
            u=max(u,U[i-1]) if c[i-1]>U[i-1] else u;d=min(d,D[i-1]) if c[i-1]<D[i-1] else d
            T[i]=1 if T[i-1]==-1 and c[i]>D[i-1] else -1 if T[i-1]==1 and c[i]<U[i-1] else T[i-1]
        U[i],D[i]=u,d
    return T,U,D,a
def ix(x): x.index=pd.to_datetime(x["date"].astype(int).astype(str));return x[["open","high","low","close","volume"]].astype(float)
d=ix(fchart("053800","day",6000));print("일봉",len(d),d.index[0].date(),d.index[-1].date());print(d["2026-09-14":"2026-10-08"].to_string())
A={"open":"first","high":"max","low":"min","close":"last"}
M0=ix(fchart("053800","month",400));print("네이버 월봉",len(M0),M0.index[0].date());print(M0.tail(30).to_string())
for cut in("2026-09-22","2026-09-30","2026-10-06"):
    x=d[:cut];m=x.groupby(x.index.to_period("M")).agg(A);w=x.groupby(x.index.to_period("W-SUN")).agg(A)
    for nm,z in(("일",x),("주",w),("월",m),("월(최근 130개)",m.tail(130)),("월(최근 120개)",m.tail(120)),("월(최근 60개)",m.tail(60))):
        h,l,c=(z[q].to_numpy(float) for q in("high","low","close"));o=[]
        for lab,kw in(("20·3",{}),("20·3 SMA",{"sma":True}),("10·3",{"n":10}),("10·3 SMA",{"n":10,"sma":True}),("14·3",{"n":14}),("20·2",{"k":2}),("7·3",{"n":7})):
            T,U,D,a=st(h,l,c,**kw);o.append(f"{lab}:{'매수' if T[-1]==1 else '매도'}(넘을선 {D[-2]:.0f}, 받칠선 {U[-2]:.0f})")
        print("ST",cut,nm,len(z),f"종가{c[-1]:.0f}",*o)
x=d;m=x.groupby(x.index.to_period("M")).agg(A);h,l,c=(m[q].to_numpy(float) for q in("high","low","close"));T,U,D,a=st(h,l,c);print(pd.DataFrame(dict(c=c,T=T,U=U,D=D,atr=a),index=m.index).tail(80).round(0).to_string())
