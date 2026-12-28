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
        T,_=supertrend(h,l,c);_,col,_,_=sqzmom(h,l,c);W=lab.done(d,"W-SUN");M=lab.done(d,"M");on=(T==1)&(W==1)&(M==1);age,gain,_=S.signal_age(on,c)
        b,s,dv,ln=S.ind40(d);GD=np.column_stack([b[:,S._pos(S.BUY,g)].mean(1) for g in S.BUY]+[s[:,S._pos(S.SELL,g)].mean(1) for g in S.SELL])
        liq=(d["close"]*d["volume"]).rolling(20).mean().to_numpy()>=CFG["lim"];liq[:CFG["w0"]]=False
        sw,cw,_,wl=lab.asof(d,"W-SUN");sm,cm,*_=lab.asof(d,"M");ST=(T==1)&(sw==1)&(sm==1);SQ=(col==2)&(cw==2)&(cm==2)
        Z=ewave.zig(h,l,c);k_s=False;atl=ln;chd=CH(h,l,c);vr=v/np.maximum(np.r_[np.nan,pd.Series(v).rolling(20).mean().to_numpy()[:-1]],1e-9);hi90=d["high"].rolling(90,min_periods=60).max().to_numpy()
        HF={};a14=S.rma(S.true_range(h,l,c),14)/c;m60=d['close'].rolling(60).mean().to_numpy();m120=d['close'].rolling(120).mean().to_numpy();m200=d['close'].rolling(200).mean().to_numpy();vv=pd.Series(c*v);v5=vv.rolling(5).mean().to_numpy();v60=vv.rolling(60).mean().to_numpy();sch=np.r_[True,sw[1:]!=sw[:-1]];swa=np.arange(n)-np.maximum.accumulate(np.where(sch,np.arange(n),0));dch=np.r_[True,T[1:]!=T[:-1]];da=np.arange(n)-np.maximum.accumulate(np.where(dch,np.arange(n),0));lo52=d['low'].rolling(CFG['yr'],min_periods=100).min().to_numpy()
        for t,per in(("W","W-SUN"),("M","M")):
            lb=d.index.to_period(per);X=d.groupby(lb).agg(AGG);g=d.groupby(lb);HF[t]=({x:X[x].to_numpy(float) for x in X},X.index.get_indexer(lb),g["open"].transform("first").to_numpy(),g["high"].cummax().to_numpy(),g["low"].cummin().to_numpy(),g["volume"].cumsum().to_numpy())
        def htf(t,i):
            X,pos,O,Hh,Ll,V=HF[t];p=pos[i];z=max(0,p-129)
            return S.last_groups({"open":np.r_[X["open"][z:p],O[i]],"high":np.r_[X["high"][z:p],Hh[i]],"low":np.r_[X["low"][z:p],Ll[i]],"close":np.r_[X["close"][z:p],c[i]],"volume":np.r_[X["volume"][z:p],V[i]]})
        L=(30,90,180,365) if m=="crypto" else (63,126,189,252);ix=CFG["up"].get(CFG["mk"].get(k,"KOSPI") if m=="kr" else m);up=ix.reindex(d.index,method="ffill").to_numpy() if ix is not None else np.zeros(n,bool)
        hi52=d["high"].rolling(CFG["yr"],min_periods=100).max().to_numpy();ma5=d["close"].rolling(5).mean().to_numpy();R=[]
        for i in np.where(CFG["cal"].reindex(d.index,fill_value=False).to_numpy(bool)&liq)[0]:
            if i<L[3]: continue
            p=o[i+1] if i+1<n else c[i]
            if not p>0: continue
            rs=2*c[i]/c[i-L[0]]+c[i]/c[i-L[1]]+c[i]/c[i-L[2]]+c[i]/c[i-L[3]];f=[c[i+q]/p-1-CFG["fee"] if i+q<n else np.nan for q in(20,60)];dd=l[i+1:i+21].min()/p-1 if i+20<n else np.nan;mx=c[i+1:i+121].max()/p-1 if i+120<n else np.nan;f120=c[i+120]/p-1-CFG['fee'] if i+120<n else np.nan;ret=c[-1]/p-1
            sg=TH.stage(c[max(0,i-499):i+1],CFG['yr']);sg=sg[0] if sg else np.nan;rr=kk=nb=ns=np.nan;smp=k_s and i%2==0;g=[np.nan]*8;w3=[np.nan]*6
            if ST[i] or smp or (T[i]==1 and sw[i]==1):
                x=S.blend(GD[i],htf("W",i),htf("M",i));g=[x[q] for q in S.GN]
            if smp or (T[i]==1 and sw[i]==1):
                z0=max(0,i-CFG['win']+1);h_,l_,c_=h[z0:i+1],l[z0:i+1],c[z0:i+1];z=ewave.read(h_,l_,ewave.zig(h_,l_,c_),len(c_)-1);p0=c[i];L3=[q for q in(chd[i],atl[i],wl[i]) if q==q and 0<q<p0]
                w3=[z["c"] if z else 0,z["T2"]/p0-1 if z else np.nan,1-max(L3)/p0 if L3 else .1,cw[i],cm[i],col[i]]
            if g[0]==g[0]:
                wp=S.wave_parts(w3[0],w3[1],w3[2]) if w3[0]==w3[0] else (.3,0,.5,.5);nb,ns=S.raw_scores(dict(zip(S.GN,g)),on[i],age[i],gain[i] if on[i] else 0,dv[i],wp)
            if T[i]==1 and sw[i]==1:
                hh=p;q=n-1;rr=c[-1]/p-1-CFG["fee"]
                for t in range(i+1,n-1):
                    hh=max(hh,c[t])
                    if c[t]<.9*p or W[t]==-1 or(hh>=2*p and c[t]<.75*hh): q=t+1;rr=o[t+1]/p-1-CFG["fee"];break
                kk=q-i-1
            if not(smp or(T[i]==1 and sw[i]==1)): R.append((d.index[i],k,rs)+(np.nan,)*NC+(m60[i]<c[i],m120[i]<c[i],m200[i]<c[i],c[i]/c[i-5]-1,c[i]/c[i-20]-1,v5[i],v60[i],f[1]));continue
            R.append((d.index[i],k,rs,ST[i],SQ[i],on[i],T[i],sw[i],sm[i],min(age[i],999) if on[i] else np.nan,gain[i] if on[i] else 0.,dv[i],c[i]/hi52[i]-1,c[i]/hi90[i]-1,vr[i],bool(up[i]),smp,*g,*w3,nb,ns,sg,f[0],dd,rr,kk,c[i],a14[i],c[i]/m200[i]-1,c[i]/lo52[i]-1,swa[i],da[i],mx,f120,ret,m60[i]<c[i],m120[i]<c[i],m200[i]<c[i],c[i]/c[i-5]-1,c[i]/c[i-20]-1,v5[i],v60[i],f[1]))
        z=d.index>=pd.Timestamp('2026-06-15');return R,pd.DataFrame(dict(k=k,o=o,h=h,l=l,c=c,w=W),index=d.index)[z]
    except Exception as ex: return repr(ex)[:300]
def main():
    m,a,b=sys.argv[1].split("-");a,b=int(a),int(b);tb=lab.B.load_table;full=tb(m);lab.B.load_table=lambda k:(full.sort_values("시총_백만달러",ascending=False).head(2500) if k=="us" else full).iloc[a::b] if k==m else tb(k)
    H=lab.load(m);log(m,a,len(H));CFG.update(m=m,lim={"kr":1e9,"us":1e7,"crypto":1e6}[m],w0=260 if m!="crypto" else 210,fee=B.FEE[m],yr=365 if m=="crypto" else 252,win=WIN[m],mk={})
    if m=="kr": CFG["mk"]=full.assign(t=full["티커"].astype(str).str.zfill(6)).set_index("t")["시장"].to_dict();IX={k:(lambda x:pd.Series(x["close"].to_numpy(float),index=pd.to_datetime(x["date"].astype(int).astype(str))))(fchart(k,"day",2700)) for k in("KOSPI","KOSDAQ")}
    elif m=="us": import yfinance as yf;x=yf.Ticker("SPY").history(period="10y")["Close"];x.index=x.index.tz_localize(None).normalize();IX={"us":x}
    else: IX={"crypto":H["BTCUSDT"]["close"]} if "BTCUSDT" in H else {}
    CFG["up"]={k:x>x.rolling(120).mean() for k,x in IX.items()};x=next(iter(IX.values()));di=x.index;p=di.to_period("W-SUN");CFG["cal"]=pd.Series(di>=pd.Timestamp("2026-06-22"),index=di)
    r=work(next(iter(H.items())));print("첫",r if isinstance(r,str) else len(r[0]) if r else 0)
    with mp.get_context("fork").Pool(4) as q: Z=q.map(work,list(H.items()),chunksize=2)
    er=[z for z in Z if isinstance(z,str)];print("ERR",len(er),er[:3])
    R=pd.DataFrame([x for z in Z if isinstance(z,tuple) for x in z[0]],columns="dt k rs st sq on sd sw sm age gain dv hi h9 vr up smp b1 b2 b3 b4 b5 s1 s2 s3 wv t2 lo cw cm cd nb ns sg f20 dd rr kk px atr d200 up52 swa da mx f120 ret a60 a120 a200 r5 r20 v5 v60 f60".split());R["m"]=m;R.to_pickle("out.pkl");PP=pd.concat([z[1] for z in Z if isinstance(z,tuple)]).assign(m=m);IXX=pd.concat([pd.DataFrame({"k":"IX_"+k,"o":np.nan,"h":np.nan,"l":np.nan,"c":x,"w":(x>x.rolling(120).mean()).astype(float),"m":m})[x.index>=pd.Timestamp("2026-06-15")] for k,x in IX.items()]);pd.concat([PP,IXX]).rename_axis("dt").reset_index().to_pickle("px.pkl");log("끝",len(R),R.st.mean())
if __name__=="__main__": main()
