"""매주 마지막 거래일 종가에 순위를 매겨 5개를 고르면 어땠나"""
import sys,time
import numpy as np,pandas as pd,multiprocessing as mp
import lab,score as S,backtest as B
from collector import fchart,log
from indicators import supertrend,sqzmom
import ewave,zlib,theory as TH
S.BUY={k:v for k,v in S.BUY.items()}
AGG={**B.AGG,"volume":"sum"};NC=44;CFG={};WIN={'kr':500,'us':502,'crypto':500}
@S.njit
def _ch(c,a,hi,lo):
    n=len(c);o=np.full(n,np.nan);up=dn=np.nan;d=1
    for i in range(1,n):
        if np.isnan(a[i]) or np.isnan(hi[i]): continue
        u=hi[i]-a[i];w=lo[i]+a[i]
        if not np.isnan(up):
            d=1 if c[i]>dn else -1 if c[i]<up else d
            if c[i-1]>up: u=max(u,up)
            if c[i-1]<dn: w=min(w,dn)
        up=u;dn=w;o[i]=up if d==1 else dn
    return o
def CH(h,l,c):
    a=S.rma(S.true_range(h,l,c),22)*3;x=pd.Series(c).rolling(22);return _ch(c,a,x.max().to_numpy(),x.min().to_numpy())
def work(a):
    k,d=a;m=CFG["m"]
    try:
        o,h,l,c,v=(d[x].to_numpy(float) for x in("open","high","low","close","volume"));n=len(c)
        if n<300: return None
        T,_=supertrend(h,l,c);_,col,_,_=sqzmom(h,l,c);W=lab.done(d,"W-SUN");sw,cw,_,_=lab.asof(d,"W-SUN");sm,cm,*_=lab.asof(d,"M")
        rw=S.rsi_htf(d,"W-SUN");a20=(d["close"]*d["volume"]).rolling(20).mean().to_numpy();C=d["close"];L=(30,90,180,365) if m=="crypto" else (63,126,189,252)
        rs=(2*c/C.shift(L[0])+c/C.shift(L[1])+c/C.shift(L[2])+c/C.shift(L[3])).to_numpy();f=lambda x:np.asarray(x,np.float32);b=lambda x:np.asarray(x,np.int8)
        w0=260 if m!="crypto" else 210;dw=d.index.to_period("W-SUN");le=np.r_[dw[1:]!=dw[:-1],False]
        X=pd.DataFrame(dict(o=f(o),h=f(h),l=f(l),c=f(c),sd=b(T),sw=b(sw),sm=b(sm),cd=b(col),cw=b(cw),cm=b(cm),wc=b(W),we=le,rw=f(rw),a20=f(a20),rs=f(rs)),index=d.index).iloc[w0:]
        X.insert(0,"k",k);return X
    except Exception as ex: return repr(ex)[:300]
def main():
    m,a,b=sys.argv[1].split("-");a,b=int(a),int(b);tb=lab.B.load_table;full=tb(m);lab.B.load_table=lambda k:(full.sort_values("시총_백만달러",ascending=False).head(2500) if k=="us" else full).iloc[a::b] if k==m else tb(k)
    H=lab.load(m);log(m,a,len(H));CFG.update(m=m,lim={"kr":1e9,"us":1e7,"crypto":1e6}[m],w0=260 if m!="crypto" else 210,fee=B.FEE[m],yr=365 if m=="crypto" else 252,win=WIN[m],mk={})
    if m=="kr": CFG["mk"]=full.assign(t=full["티커"].astype(str).str.zfill(6)).set_index("t")["시장"].to_dict();IX={k:(lambda x:pd.Series(x["close"].to_numpy(float),index=pd.to_datetime(x["date"].astype(int).astype(str))))(fchart(k,"day",2700)) for k in("KOSPI","KOSDAQ")}
    elif m=="us": import yfinance as yf;x=yf.Ticker("SPY").history(period="10y")["Close"];x.index=x.index.tz_localize(None).normalize();IX={"us":x}
    else: IX={"crypto":H["BTCUSDT"]["close"]} if "BTCUSDT" in H else {}
    CFG["up"]={k:x>x.rolling(120).mean() for k,x in IX.items()};x=next(iter(IX.values()));di=x.index;p=di.to_period("W-SUN");CFG["cal"]=pd.Series(di>=pd.Timestamp("2026-06-22"),index=di)
    r=work(next(iter(H.items())));print("첫",r if isinstance(r,str) else None if r is None else len(r))
    with mp.get_context("fork").Pool(4) as q: Z=q.map(work,list(H.items()),chunksize=2)
    er=[z for z in Z if isinstance(z,str)];print("ERR",len(er),er[:3])
    P=pd.concat([z for z in Z if isinstance(z,pd.DataFrame)]).rename_axis("dt").reset_index();P["m"]=m;P.to_pickle("out.pkl")
    pd.concat([pd.DataFrame({"m":m,"k":k,"dt":x.index,"c":x.to_numpy()}) for k,x in IX.items()]).to_pickle("px.pkl");log("끝",len(P))
if __name__=="__main__": main()
