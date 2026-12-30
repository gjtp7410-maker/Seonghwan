"""미국·코인 모델 시험 자료: 종목마다 날마다의 신호와, 후보일의 이론 판정(카드와 같은 함수)"""
import sys,time,json
import numpy as np,pandas as pd,multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import lab,theory,ewave
from collector import get,BINANCE,STABLE,log
from indicators import supertrend,sqzmom
M,A,B_=sys.argv[1].split("-");A,B_=int(A),int(B_);CR=M=="crypto";YR=365 if CR else 252
def J(s):
    P=((s or "").split("|")+[""]*9)[:9];o=[]
    for q in P:
        a,_,b=q.partition(":");b0=b.split(",")[0] if b else "";o+=[float(a) if a else np.nan,float(b0) if b0 else np.nan]
    return o
def us():
    import yfinance as yf
    t=lab.B.load_table("us").sort_values("시총_백만달러",ascending=False)["티커"].head(3000).tolist()[A::B_];H={}
    if A==0: t=["SPY","QQQ","IWM"]+t
    for i in range(0,len(t),60):
        for a in range(4):
            try:
                x=yf.download(t[i:i+60],start="2011-01-01",interval="1d",group_by="ticker",auto_adjust=True,progress=False)
                for s in t[i:i+60]:
                    if s in x.columns.get_level_values(0):
                        y=x[s][["Open","High","Low","Close","Volume"]].dropna().rename(columns=str.lower)
                        if len(y): H[s]=y
                break
            except Exception as e: log("재시도",repr(e)[:100]);time.sleep(15)
        time.sleep(1)
    return H
def crypto():
    b=BINANCE[0];info=get(f"{b}/api/v3/exchangeInfo").json()["symbols"]
    S=[(x["symbol"],x["status"]) for x in info if x["quoteAsset"]=="USDT" and x["baseAsset"] not in STABLE and not (x["baseAsset"].endswith(("UP","DOWN","BULL","BEAR")) and x["status"]!="TRADING")]
    log("코인",len(S),"거래중",sum(s=="TRADING" for _,s in S));S=[s for s,_ in S][A::B_]
    def f(s):
        rows=[];end=None
        try:
            for _ in range(5):
                k=get(f"{b}/api/v3/klines",params={"symbol":s,"interval":"1d","limit":1000,**({"endTime":end} if end else {})}).json()
                if not k: break
                rows=k+rows;end=k[0][0]-1
                if len(k)<1000: break
            return s,pd.DataFrame({n:[float(x[j]) for x in rows] for n,j in(("open",1),("high",2),("low",3),("close",4),("volume",7))},index=pd.to_datetime([x[0] for x in rows],unit="ms"))
        except Exception as e: log(s,repr(e)[:80]);return s,None
    with ThreadPoolExecutor(5) as ex: return dict(ex.map(f,S))
def run(x):  # 연속으로 참인 날 수
    n=len(x);i=np.arange(n);last=np.maximum.accumulate(np.where(x,-1,i));return i-last
def work(a):
    k,d=a
    try:
        d=d[(d[["open","high","low","close"]]>0).all(axis=1)];d=d[~d.index.duplicated()].sort_index().astype(float);n=len(d)
        w0=260 if not CR else 210
        if n<w0+5: return (k,d[["open","close"]],None,None,None) if k in("SPY","QQQ","IWM") else None
        o,h,l,c,v=(d[x].to_numpy(float) for x in("open","high","low","close","volume"))
        T,_=supertrend(h,l,c);_,cd,_,_=sqzmom(h,l,c);sw,cw,*_=lab.asof(d,"W-SUN");sm,cm,*_=lab.asof(d,"M")
        i=np.arange(n);ch=np.r_[True,T[1:]!=T[:-1]];ad=i-np.maximum.accumulate(np.where(ch,i,0));aw=run(sw==1)
        C=d["close"];pc=np.r_[np.nan,c[:-1]];tr=np.fmax(h,pc)-np.fmin(l,pc);atr=pd.Series(tr/c).rolling(14).mean().to_numpy()*100
        m60,m120=C.rolling(60).mean().to_numpy(),C.rolling(120).mean().to_numpy();tie=((C.rolling(15).max()/C.rolling(15).min()-1)*100).to_numpy()
        val=C if False else (d["volume"] if CR else C*d["volume"]);a20=val.rolling(20).mean().to_numpy();vr=(d["volume"]/d["volume"].rolling(20).mean().shift(1)).to_numpy()
        L=(30,90,180,365) if CR else (63,126,189,252);rs=(2*C/C.shift(L[0])+C/C.shift(L[1])+C/C.shift(L[2])+C/C.shift(L[3])).to_numpy()
        if CR: rs=np.where(np.isnan(rs),(2*C/C.shift(30)+3*C/C.shift(90)).to_numpy(),rs)
        hi=(C/d["high"].rolling(YR,min_periods=100).max()-1).to_numpy()*100;brk=c>C.rolling(55).max().shift(1).to_numpy()
        F=np.column_stack([o,c,m60,m120,rs]).astype(np.float32);G=np.column_stack([atr,tie,np.log10(np.maximum(a20,1)),vr,hi]).astype(np.float16);I=np.column_stack([T,sw,sm,cd,cw,cm,np.minimum(ad,120),np.minimum(aw,120)]).astype(np.int8)
        lim=np.log10(1e6 if CR else 5e6);newb=brk&~np.r_[False,brk[:-1]]
        E=(T==1)&(sw==1)&(((ad<=21)&(aw<=21))|((ad<=1)&(aw<=60))|(newb&(aw<=60)))&(G[:,2]>=lim);E[:w0]=False;R=[]
        for t in np.flatnonzero(E):
            x=d.iloc[max(0,t-499):t+1];f=theory.fields(x,YR);w=ewave.fields(x)[0];q=f.get("와인스타인");z=w.get("파동");R.append(J(f.get("이론"))+[np.nan if q is None else q,np.nan if z is None else z])
        return k,d.index[w0:],F[w0:],(G[w0:],I[w0:]),(np.flatnonzero(E)-w0,np.array(R,np.float32).reshape(-1,20))
    except Exception as ex: return repr(ex)[:200]
if __name__=="__main__":
    t0=time.time();H=us() if M=="us" else crypto();log(M,A,len(H),"받음",round(time.time()-t0));H={k:v for k,v in H.items() if v is not None and len(v)}
    with mp.get_context("fork").Pool(4) as q: Z=q.map(work,list(H.items()),chunksize=2)
    er=[z for z in Z if isinstance(z,str)];log("오류",len(er),er[:3]);Z=[z for z in Z if isinstance(z,tuple) and z[2] is not None];log("종목",len(Z),"후보",sum(len(z[4][0]) for z in Z),round(time.time()-t0))
    n=[len(z[1]) for z in Z];ne=[len(z[4][0]) for z in Z]
    np.savez_compressed("out.npz",k=np.array([z[0] for z in Z]),n=n,ne=ne,d=np.concatenate([z[1].to_numpy().astype("datetime64[D]").astype(np.int32) for z in Z]),F=np.vstack([z[2] for z in Z]),G=np.vstack([z[3][0] for z in Z]),I=np.vstack([z[3][1] for z in Z]),et=np.concatenate([z[4][0] for z in Z]),E=np.vstack([z[4][1] for z in Z]).astype(np.float16))
