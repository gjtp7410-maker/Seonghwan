"""매주 마지막 거래일 종가에 순위를 매겨 5개를 고르면 어땠나"""
import sys,time
import numpy as np,pandas as pd,multiprocessing as mp
import lab,score as S,backtest as B
from collector import fchart,log
from indicators import supertrend,sqzmom
AGG={**B.AGG,"volume":"sum"};CFG={}
def work(a):
    k,d=a;m=CFG["m"]
    try:
        o,h,l,c,v=(d[x].to_numpy(float) for x in("open","high","low","close","volume"));n=len(c)
        if n<300: return None
        T,_=supertrend(h,l,c);_,col,_,_=sqzmom(h,l,c);W=lab.done(d,"W-SUN");M=lab.done(d,"M");on=(T==1)&(W==1)&(M==1);age,gain,_=S.signal_age(on,c)
        b,s,dv,_=S.ind40(d);GD=np.column_stack([b[:,S._pos(S.BUY,g)].mean(1) for g in S.BUY]+[s[:,S._pos(S.SELL,g)].mean(1) for g in S.SELL])
        liq=(d["close"]*d["volume"]).rolling(20).mean().to_numpy()>=CFG["lim"];liq[:CFG["w0"]]=False
        sw,cw,*_=lab.asof(d,"W-SUN");sm,cm,*_=lab.asof(d,"M");ST=(T==1)&(sw==1)&(sm==1);SQ=(col==2)&(cw==2)&(cm==2)
        HF={}
        for t,per in(("W","W-SUN"),("M","M")):
            lb=d.index.to_period(per);X=d.groupby(lb).agg(AGG);g=d.groupby(lb);HF[t]=({x:X[x].to_numpy(float) for x in X},X.index.get_indexer(lb),g["open"].transform("first").to_numpy(),g["high"].cummax().to_numpy(),g["low"].cummin().to_numpy(),g["volume"].cumsum().to_numpy())
        def htf(t,i):
            X,pos,O,Hh,Ll,V=HF[t];p=pos[i];z=max(0,p-129)
            return S.last_groups({"open":np.r_[X["open"][z:p],O[i]],"high":np.r_[X["high"][z:p],Hh[i]],"low":np.r_[X["low"][z:p],Ll[i]],"close":np.r_[X["close"][z:p],c[i]],"volume":np.r_[X["volume"][z:p],V[i]]})
        L=(30,90,180,365) if m=="crypto" else (63,126,189,252);ix=CFG["up"].get(CFG["mk"].get(k,"KOSPI") if m=="kr" else m);up=ix.reindex(d.index,method="ffill").to_numpy() if ix is not None else np.zeros(n,bool)
        hi52=d["high"].rolling(CFG["yr"],min_periods=100).max().to_numpy();ma5=d["close"].rolling(5).mean().to_numpy();R=[]
        for i in np.where(CFG["cal"].reindex(d.index,fill_value=False).to_numpy(bool)&liq)[0]:
            if i<L[3] or i+1>=n: continue
            p=o[i+1]
            if not p>0: continue
            rs=2*c[i]/c[i-L[0]]+c[i]/c[i-L[1]]+c[i]/c[i-L[2]]+c[i]/c[i-L[3]];f=[c[i+q]/p-1-CFG["fee"] if i+q<n else np.nan for q in(20,60)];dd=l[i+1:i+21].min()/p-1 if i+20<n else np.nan
            by=se=rr=kk=np.nan
            if ST[i]:
                x,y=S.raw_scores(S.blend(GD[i],htf("W",i),htf("M",i)),on[i],age[i],gain[i] if on[i] else 0,dv[i])
                if np.isfinite(x) and np.isfinite(y): x,y=S.final_scores(np.array([x]),np.array([y]),on[i:i+1],age[i:i+1],m);by,se=x[0],y[0]
                hh=p;q=n-1;rr=c[-1]/p-1-CFG["fee"]
                for t in range(i+1,n-1):
                    hh=max(hh,c[t])
                    if c[t]<.9*p or W[t]==-1 or(hh>=2*p and c[t]<.75*hh): q=t+1;rr=o[t+1]/p-1-CFG["fee"];break
                kk=q-i-1
            R.append((d.index[i],k,rs,ST[i],SQ[i],by,se,min(age[i],999) if on[i] else np.nan,c[i]/hi52[i]-1,c[i]/ma5[i]-1,bool(up[i]),f[0],f[1],dd,rr,kk))
        return R
    except Exception as ex: return repr(ex)[:300]
def main():
    m,a,b=sys.argv[1].split("-");a,b=int(a),int(b);tb=lab.B.load_table;full=tb(m);lab.B.load_table=lambda k:(full.sort_values("시총_백만달러",ascending=False).head(2500) if k=="us" else full).iloc[a::b] if k==m else tb(k)
    H=lab.load(m);log(m,a,len(H));CFG.update(m=m,lim={"kr":1e9,"us":1e7,"crypto":1e6}[m],w0=260 if m!="crypto" else 210,fee=B.FEE[m],yr=365 if m=="crypto" else 252,mk={})
    if m=="kr": CFG["mk"]=full.assign(t=full["티커"].astype(str).str.zfill(6)).set_index("t")["시장"].to_dict();IX={k:(lambda x:pd.Series(x["close"].to_numpy(float),index=pd.to_datetime(x["date"].astype(int).astype(str))))(fchart(k,"day",2700)) for k in("KOSPI","KOSDAQ")}
    elif m=="us": import yfinance as yf;x=yf.Ticker("SPY").history(period="10y")["Close"];x.index=x.index.tz_localize(None).normalize();IX={"us":x}
    else: IX={"crypto":H["BTCUSDT"]["close"]} if "BTCUSDT" in H else {}
    CFG["up"]={k:x>x.rolling(120).mean() for k,x in IX.items()};x=next(iter(IX.values()));di=x.index;p=di.to_period("W-SUN");CFG["cal"]=pd.Series(np.r_[p[1:]!=p[:-1],False],index=di)
    r=work(next(iter(H.items())));print("첫",r if isinstance(r,str) else len(r or []))
    with mp.get_context("fork").Pool(4) as q: Z=q.map(work,list(H.items()),chunksize=2)
    er=[z for z in Z if isinstance(z,str)];print("ERR",len(er),er[:3])
    R=pd.DataFrame([x for z in Z if isinstance(z,list) for x in z],columns="dt k rs st sq by se age hi ma up f20 f60 dd rr kk".split());R["m"]=m;R.to_pickle("out.pkl");log("끝",len(R),R.st.mean())
if __name__=="__main__": main()
