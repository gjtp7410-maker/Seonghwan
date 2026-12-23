"""매수 점수 B 이상이면 사고 매도 점수 S 이상이면 파는 조합 비교. 점수는 카드와 똑같이 진행 중인 주·월봉까지 넣어 날마다 계산"""
import sys,time
import numpy as np,pandas as pd,multiprocessing as mp
import lab,score as S,backtest as B
from collector import fchart,log
from indicators import rma,supertrend,sqzmom,true_range,wavetrend
AGG={**B.AGG,"volume":"sum"}
BS=(50,60,70,80,85,90,95);SS=(80,85,90,95,98,99,100.5)
CFG={}
def work(a):
    k,d=a;m=CFG["m"]
    try:
        o,h,l,c,v=(d[x].to_numpy(float) for x in("open","high","low","close","volume"));n=len(c);T,_=supertrend(h,l,c);_,col,_,_=sqzmom(h,l,c);W,M=lab.done(d,"W-SUN"),lab.done(d,"M");on=(T==1)&(W==1)&(M==1);age,gain,st=S.signal_age(on,c)
        b,s,dv,_=S.ind40(d);GD=np.column_stack([b[:,S._pos(S.BUY,g)].mean(1) for g in S.BUY]+[s[:,S._pos(S.SELL,g)].mean(1) for g in S.SELL])
        liq=(d["close"]*d["volume"]).rolling(20).mean().to_numpy()>=CFG["lim"];liq[:CFG["w0"]]=False
        if not liq.any(): return None
        need=pd.Series(liq).rolling(60,min_periods=1).max().to_numpy()>0;HF={}
        for t,per in(("W","W-SUN"),("M","M")):
            lb=d.index.to_period(per);X=d.groupby(lb).agg(AGG);g=d.groupby(lb);HF[t]=({x:X[x].to_numpy(float) for x in X},X.index.get_indexer(lb),g["open"].transform("first").to_numpy(),g["high"].cummax().to_numpy(),g["low"].cummin().to_numpy(),g["volume"].cumsum().to_numpy())
        def htf(t,i):
            X,pos,O,Hh,Ll,V=HF[t];p=pos[i];z=max(0,p-129)
            return S.last_groups({"open":np.r_[X["open"][z:p],O[i]],"high":np.r_[X["high"][z:p],Hh[i]],"low":np.r_[X["low"][z:p],Ll[i]],"close":np.r_[X["close"][z:p],c[i]],"volume":np.r_[X["volume"][z:p],V[i]]})
        by=np.full(n,np.nan);se=np.full(n,np.nan)
        for i in np.where(need)[0]: by[i],se[i]=S.raw_scores(S.blend(GD[i],htf("W",i),htf("M",i)),on[i],age[i],gain[i] if on[i] else 0,dv[i])
        ok_=np.isfinite(by);by,se=(np.where(ok_,x,np.nan) for x in S.final_scores(np.nan_to_num(by),np.nan_to_num(se),on,age,m))
        f20=np.full(n,np.nan);f20[:-21]=o[21:]/o[1:-20]-1;lo=pd.Series(l)[::-1].rolling(20).min()[::-1].to_numpy();dd=np.full(n,np.nan);dd[:-1]=lo[1:]/o[1:]-1
        CAL=[(d.index[i],by[i],se[i],on[i],f20[i],dd[i]) for i in np.where(liq&ok_&np.isfinite(f20)&np.isfinite(dd))[0][::5]]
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
                R.append((nm,dt[i+1],dt[x],r-CFG["fee"],x-i-1));j=x
        now=lambda t,p,hi:W[t]==-1 or(hi>=2*p and c[t]<.75*hi)
        up=lambda q,lv:(q>=lv)&~np.r_[False,q[:-1]>=lv]
        for bq in BS:
            e=up(by,bq)
            for sq in SS:
                if sq<=100: sim(f"매수{bq}|매도{sq}|점수만",e,lambda t,p,hi:se[t]>=sq)
                sim(f"매수{bq}|매도{sq if sq<=100 else '없음'}|지금규칙도",e,lambda t,p,hi:se[t]>=sq or now(t,p,hi))
        nw=lambda x:x&~np.r_[False,x[:-1]]
        sim("기준|기본형 새신호|지금규칙",nw(on&(col!=-1)&(col!=0)),now);sim("기준|일주월 새신호|지금규칙",nw(on),now)
        for sq in SS[:-1]: sim(f"기준|일주월 새신호|매도{sq}+지금규칙",nw(on),lambda t,p,hi:se[t]>=sq or now(t,p,hi))
        if m!="crypto": # 카드의 매수 자리: 삼중 신호 → 5일선 첫 눌림 + 과열 아님 + 지수 120일선 위
            sw,cw,*_=lab.asof(d,"W-SUN");sm,cm,*_=lab.asof(d,"M");tri=(T==1)&(sw==1)&(col==2)&(cw==2)&(cm==2)&(sm==-1);wt=wavetrend(h,l,c);m5=pd.Series(c).rolling(5).mean().to_numpy();mu=CFG["up"][CFG["mk"].get(k,"KOSPI") if m=="kr" else "SPY"].reindex(d.index,method="ffill").fillna(False).to_numpy(bool);E=np.zeros(n,bool);E2=E.copy()
            for i in np.where(nw(tri))[0]:
                for j in range(i+1,min(i+20,n)):
                    if T[j]==-1: break
                    if l[j]<=m5[j]: E2[j]=wt[j]<60;E[j]=E2[j] and mu[j];break
            sim("기준|카드 매수 자리|지금규칙",E,now);sim("기준|카드 매수 자리(시장조건 없이)|지금규칙",E2,now)
        # 같은 종목을 아무 때나 사서 60봉 보유
        for i in np.where(liq)[0][::60]:
            if i+61<n: R.append(("기준|아무 때나 60봉 보유",dt[i+1],dt[i+61],o[i+61]/o[i+1]-1-CFG["fee"],60))
        return R,CAL
    except Exception as ex: return repr(ex)[:300]
def main():
    m,a,b=sys.argv[1].split("-");a,b=int(a),int(b);tb=lab.B.load_table;full=tb(m);lab.B.load_table=lambda k:(full.sort_values("시총_백만달러",ascending=False).head(2500) if k=="us" else full).iloc[a::b] if k==m else tb(k)
    H=lab.load(m);log(m,a,len(H));CFG.update(m=m,lim={"kr":1e9,"us":1e7,"crypto":1e6}[m],w0=260 if m!="crypto" else 210,fee=B.FEE[m])
    if m=="kr": CFG["mk"]=full.assign(t=full["티커"].astype(str).str.zfill(6)).set_index("t")["시장"].to_dict();IX={k:(lambda x:pd.Series(x["close"].to_numpy(float),index=pd.to_datetime(x["date"].astype(int).astype(str))))(fchart(k,"day",2700)) for k in("KOSPI","KOSDAQ")}
    elif m=="us": import yfinance as yf;x=yf.Ticker("SPY").history(period="10y")["Close"];x.index=x.index.tz_localize(None).normalize();CFG["mk"]={};IX={"SPY":x}
    else: IX={}
    CFG["up"]={k:x>x.rolling(120).mean() for k,x in IX.items()}
    t=time.time();r=work(next(iter(H.items())));print("첫 종목",round(time.time()-t,1),"초",r if isinstance(r,str) else "")
    with mp.get_context("fork").Pool(4) as p: Z=p.map(work,list(H.items()),chunksize=2)
    er=[z for z in Z if isinstance(z,str)];print("ERR",len(er),er[:3]);Z=[z for z in Z if isinstance(z,tuple)];C=pd.DataFrame([x for z in Z for x in z[1]],columns=["dt","by","se","on","f20","dd"]);C["m"]=m;C.to_pickle("cal.pkl");R=pd.DataFrame([x for z in Z for x in z[0]],columns=["nm","a","b","r","k"]);R["nm"]=R.nm.astype("category");R["m"]=m;R.to_pickle("out.pkl");log("끝",len(R),{k:x.pct_change().add(1).prod()-1 for k,x in IX.items()})
if __name__=="__main__": main()
