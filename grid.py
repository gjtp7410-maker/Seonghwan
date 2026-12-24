"""매수 점수 B 이상이면 사고 매도 점수 S 이상이면 파는 조합 비교. 점수는 카드와 똑같이 진행 중인 주·월봉까지 넣어 날마다 계산"""
import sys,time
import numpy as np,pandas as pd,multiprocessing as mp
import lab,score as S,backtest as B
from collector import fchart,log
from indicators import rma,supertrend,sqzmom,true_range,wavetrend
AGG={**B.AGG,"volume":"sum"}
BANDS=[("전체",0,101)]+[(f"{a}~{b if b<101 else 100}",a,b) for a,b in((0,30),(30,40),(40,50),(50,60),(60,70),(70,80),(80,90),(90,101))]+[(f"{a}이상",a,101) for a in(40,50,60,70,80)];SQ=(60,70,80,85,90,95,98,99)
CFG={}
def work(a):
    k,d=a;m=CFG["m"]
    try:
        o,h,l,c,v=(d[x].to_numpy(float) for x in("open","high","low","close","volume"));n=len(c);T,_=supertrend(h,l,c);_,col,_,_=sqzmom(h,l,c);W,M=lab.done(d,"W-SUN"),lab.done(d,"M");on=(T==1)&(W==1)&(M==1);age,gain,st=S.signal_age(on,c)
        b,s,dv,_=S.ind40(d);GD=np.column_stack([b[:,S._pos(S.BUY,g)].mean(1) for g in S.BUY]+[s[:,S._pos(S.SELL,g)].mean(1) for g in S.SELL])
        liq=(d["close"]*d["volume"]).rolling(20).mean().to_numpy()>=CFG["lim"];liq[:CFG["w0"]]=False
        if not liq.any(): return None
        # 물어본 조건: 화면에 보이는 그대로(진행 중인 주·월봉 포함) 슈퍼트렌드 일·주·월 매수 + SQZMOM 일·주·월 연초록
        sw,cw,*_=lab.asof(d,"W-SUN");sm,cm,*_=lab.asof(d,"M");ST=(T==1)&(sw==1)&(sm==1)&(col==2)&(cw==2)&(cm==2);ST[:CFG["w0"]]=False;HF={}
        if not (ST&liq).any(): return None
        for t,per in(("W","W-SUN"),("M","M")):
            lb=d.index.to_period(per);X=d.groupby(lb).agg(AGG);g=d.groupby(lb);HF[t]=({x:X[x].to_numpy(float) for x in X},X.index.get_indexer(lb),g["open"].transform("first").to_numpy(),g["high"].cummax().to_numpy(),g["low"].cummin().to_numpy(),g["volume"].cumsum().to_numpy())
        def htf(t,i):
            X,pos,O,Hh,Ll,V=HF[t];p=pos[i];z=max(0,p-129)
            return S.last_groups({"open":np.r_[X["open"][z:p],O[i]],"high":np.r_[X["high"][z:p],Hh[i]],"low":np.r_[X["low"][z:p],Ll[i]],"close":np.r_[X["close"][z:p],c[i]],"volume":np.r_[X["volume"][z:p],V[i]]})
        by=np.full(n,np.nan);se=np.full(n,np.nan);dn=np.zeros(n,bool)
        def SC(i):
            if not dn[i]:
                dn[i]=True;x,y=S.raw_scores(S.blend(GD[i],htf("W",i),htf("M",i)),on[i],age[i],gain[i] if on[i] else 0,dv[i])
                if np.isfinite(x) and np.isfinite(y): x,y=S.final_scores(np.array([x]),np.array([y]),on[i:i+1],age[i:i+1],m);by[i],se[i]=x[0],y[0]
            return se[i]
        for i in np.where(ST&liq)[0]: SC(i)
        ix=CFG["ix"].get(CFG["mk"].get(k,"KOSPI") if m=="kr" else m);ix=ix.reindex(d.index,method="ffill").to_numpy(float) if ix is not None else np.full(n,np.nan)
        CAL=[(d.index[i],by[i],se[i]) for i in np.where(ST&liq&np.isfinite(by))[0]]
        dt=d.index.to_numpy();R=[]
        def sim(nm,ent,ex):
            """ent·ex: 봉 마감 때 판단 → 다음 봉 시가. 공통 손절 -10%"""
            j=0;idx=np.where(ent&liq)[0]
            for i in idx:
                if i<j or i+1>=n: continue
                p=o[i+1];hi=p;x=n-1;r=c[-1]/p-1
                for t in range(i+1,n-1):
                    hi=max(hi,c[t])
                    if c[t]<.9*p or ex(t,p,hi): x=t+1;r=o[t+1]/p-1;break
                R.append((nm,dt[i+1],dt[x],r-CFG["fee"],x-i-1,ix[x]/ix[i+1]-1));j=x
        now=lambda t,p,hi:W[t]==-1 or(hi>=2*p and c[t]<.75*hi)
        nw=lambda x:x&~np.r_[False,x[:-1]]
        for bn,lo_,hi_ in BANDS:
            e=nw(ST&(by>=lo_)&(by<hi_))
            sim(f"{bn}|없음|지금규칙",e,now)
            for sq in SQ:
                q=e&(se<sq);sim(f"{bn}|{sq}|점수만",q,lambda t,p,hi:SC(t)>=sq);sim(f"{bn}|{sq}|지금규칙도",q,lambda t,p,hi:now(t,p,hi) or SC(t)>=sq)
        sim("새로 켜진 날|없음|지금규칙",nw(ST),now)
        return R,CAL
    except Exception as ex: return repr(ex)[:300]
def main():
    m,a,b=sys.argv[1].split("-");a,b=int(a),int(b);tb=lab.B.load_table;full=tb(m);lab.B.load_table=lambda k:(full.sort_values("시총_백만달러",ascending=False).head(2500) if k=="us" else full).iloc[a::b] if k==m else tb(k)
    H=lab.load(m);log(m,a,len(H));CFG.update(m=m,lim={"kr":1e9,"us":1e7,"crypto":1e6}[m],w0=260 if m!="crypto" else 210,fee=B.FEE[m])
    if m=="kr": CFG["mk"]=full.assign(t=full["티커"].astype(str).str.zfill(6)).set_index("t")["시장"].to_dict();IX={k:(lambda x:pd.Series(x["close"].to_numpy(float),index=pd.to_datetime(x["date"].astype(int).astype(str))))(fchart(k,"day",2700)) for k in("KOSPI","KOSDAQ")}
    elif m=="us": import yfinance as yf;x=yf.Ticker("SPY").history(period="10y")["Close"];x.index=x.index.tz_localize(None).normalize();CFG["mk"]={};IX={"SPY":x}
    else: IX={}
    if m=="crypto": CFG["mk"]={};IX={"crypto":H["BTCUSDT"]["close"]} if "BTCUSDT" in H else {};print(list(H)[:2],len(IX))
    if m=="us": IX={"us":IX["SPY"]}
    CFG["ix"]=IX;CFG["up"]={k:x>x.rolling(120).mean() for k,x in IX.items()}
    t=time.time();r=work(next(iter(H.items())));print("첫 종목",round(time.time()-t,1),"초",r if isinstance(r,str) else "")
    with mp.get_context("fork").Pool(4) as p: Z=p.map(work,list(H.items()),chunksize=2)
    er=[z for z in Z if isinstance(z,str)];print("ERR",len(er),er[:3]);Z=[z for z in Z if isinstance(z,tuple)];C=pd.DataFrame([x for z in Z for x in z[1]],columns=["dt","by","se"]);C["m"]=m;C.to_pickle("cal.pkl");R=pd.DataFrame([x for z in Z for x in z[0]],columns=["nm","a","b","r","k","x"]);R["nm"]=R.nm.astype("category");R["m"]=m;R.to_pickle("out.pkl");log("끝",len(R),{k:x.pct_change().add(1).prod()-1 for k,x in IX.items()})
if __name__=="__main__": main()
