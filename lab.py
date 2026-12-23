"""매수·매도 점수, 봉별 RSI, 엘리어트 파동 목표가 시험"""
import sys,time,warnings;warnings.filterwarnings("ignore")
import numpy as np,pandas as pd,json
from concurrent.futures import ThreadPoolExecutor
import backtest as B, score as S
from collector import fchart,get,BINANCE,log
from indicators import true_range,rma,supertrend,sqzmom
njit=S.njit
AGG={**B.AGG}
def load(m):
    H={}
    if m=="kr":
        t=B.load_table("kr");codes=t["티커"].astype(str).str.zfill(6)
        def f(c):
            try: d=fchart(c,"day",2700);d.index=pd.to_datetime(d["date"].astype(int).astype(str));return c,d[["open","high","low","close","volume"]]
            except Exception: return c,None
        with ThreadPoolExecutor(8) as ex: H=dict(ex.map(f,codes))
    elif m=="us":
        import yfinance as yf
        t=B.load_table("us").sort_values("시총_백만달러",ascending=False)["티커"].head(2500).tolist()
        for i in range(0,len(t),100):
            for a in range(3):
                try:
                    x=yf.download(t[i:i+100],period="10y",interval="1d",group_by="ticker",auto_adjust=True,progress=False)
                    for s in t[i:i+100]:
                        if s in x.columns.get_level_values(0): H[s]=x[s][["Open","High","Low","Close","Volume"]].dropna().rename(columns=str.lower)
                    break
                except Exception: time.sleep(10)
            time.sleep(1)
    else:
        t=B.load_table("crypto").sort_values("거래대금_백만USDT",ascending=False)["티커"].head(250)
        def f(s):
            rows=[];end=None
            try:
                for _ in range(3):
                    k=get(f"{BINANCE[0]}/api/v3/klines",params={"symbol":s,"interval":"1d","limit":1000,**({"endTime":end} if end else {})}).json()
                    if not k: break
                    rows=k+rows;end=k[0][0]-1
                    if len(k)<1000: break
                return s,pd.DataFrame({n:[float(x[j]) for x in rows] for n,j in(("open",1),("high",2),("low",3),("close",4),("volume",5))},index=pd.to_datetime([x[0] for x in rows],unit="ms"))
            except Exception: return s,None
        with ThreadPoolExecutor(6) as ex: H=dict(ex.map(f,t))
    o={}
    for k,v in H.items():
        if v is None: continue
        v=v[(v[["open","high","low","close"]]>0).all(axis=1)];v=v[~v.index.duplicated()].sort_index()
        if len(v)>300: o[k]=v.astype(float)
    return o



ST_LEN=20
T12 = np.arange(12); ST_, S2 = T12.sum(), (T12**2).sum()
def lr_last(w):
    b = (12*(w@T12) - ST_*w.sum())/(12*S2-ST_**2); return (w.sum()-b*ST_)/12 + b*11

def st_state(h,l,c):
    atr=rma(true_range(h,l,c),ST_LEN); n=len(c); U=np.full(n,np.nan); D=U.copy(); T=np.zeros(n,int); src=(h+l)/2; pu=pd_=np.nan; t=1
    for i in range(n):
        if np.isnan(atr[i]): continue
        u,d=src[i]-3*atr[i],src[i]+3*atr[i]
        if not np.isnan(pu):
            u=max(u,pu) if c[i-1]>pu else u; d=min(d,pd_) if c[i-1]<pd_ else d
            t=1 if t==-1 and c[i]>pd_ else -1 if t==1 and c[i]<pu else t
        U[i],D[i],T[i]=u,d,t; pu,pd_=u,d
    return atr,U,D,T

def asof(d,per):
    """매일 종가 시점에 트레이딩뷰에 보이는(진행 중 봉 포함) 상위봉 ST·SQZ색, 그리고 완성봉 기준 ST와 선"""
    lab=d.index.to_period(per); X=d.groupby(lab).agg(B.AGG); H,L,C=(X[k].to_numpy(float) for k in("high","low","close"))
    atr,U,D,T=st_state(H,L,C); val,_,_,_=sqzmom(H,L,C)
    s=pd.Series(C); hh=pd.Series(H).rolling(12).max(); ll=pd.Series(L).rolling(12).min(); x=(s-((hh+ll)/2+s.rolling(12).mean())/2).to_numpy()
    pos=X.index.get_indexer(lab); g=d.groupby(lab); h=g["high"].cummax().to_numpy(); l=g["low"].cummin().to_numpy(); c=d["close"].to_numpy(float)
    n=len(d); st=np.zeros(n,int); col=np.zeros(n,int); last=np.r_[pos[1:]!=pos[:-1],True]
    for i in range(n):
        p=pos[i]-1
        if p<0 or np.isnan(U[p]): continue
        st[i]=1 if T[p]==-1 and c[i]>D[p] else -1 if T[p]==1 and c[i]<U[p] else T[p]
        if p>=23:
            a=slice(p-10,p+1); m=(C[a].sum()+c[i])/12; xx=c[i]-((max(H[a].max(),h[i])+min(L[a].min(),l[i]))/2+m)/2
            v=lr_last(np.r_[x[a],xx]); pv=val[p]; col[i]=(2 if v>pv else 1) if v>0 else (-1 if v<pv else -2)
    done=np.where(last,T[pos],np.where(pos>0,T[np.maximum(pos-1,0)],0)); line=np.where(last,U[pos],np.where(pos>0,U[np.maximum(pos-1,0)],np.nan))
    return st,col,done,line





def done(d,per):
    lab=d.index.to_period(per);W=d.groupby(lab).agg(AGG);t,_=supertrend(*(W[k].to_numpy(float) for k in("high","low","close")))
    pos=W.index.get_indexer(lab);last=np.r_[pos[1:]!=pos[:-1],False];z=np.where(last,pos,pos-1);return np.where(z>=0,t[np.maximum(z,0)],0)
@njit
def touch(o,h,l,up,dn,H):
    """다음 날 시가에 사서 +up과 -dn 중 먼저 닿은 쪽(1/-1), H봉 안에 못 닿으면 0. 같은 봉이면 손실로"""
    n=len(o);r=np.full(n,np.nan)
    for i in range(n-1-H):
        p=o[i+1];x=0.
        for j in range(i+1,i+1+H):
            if l[j]<=p*(1-dn): x=-1.;break
            if h[j]>=p*(1+up): x=1.;break
        r[i]=x
    return r
@njit
def hit(o,h,l,i,T,iv,H):
    """i봉 마감 뒤 다음 시가 진입: 목표 T와 무효선 iv 중 먼저 닿은 쪽"""
    n=len(o);p=o[i+1]
    if p>=T or p<=iv: return 9.,0
    for j in range(i+1,min(n,i+1+H)):
        if l[j]<=iv: return -1.,j-i
        if h[j]>=T: return 1.,j-i
    return (0.,H) if i+1+H<=n else (8.,0)
def fit(X,y,ctl,it=600):
    """계수가 음수가 되지 않는 로지스틱 회귀. ctl(변동성)은 부호 제한 없이 통제만 한다"""
    r=np.random.default_rng(0);k=r.choice(len(y),min(len(y),250000),False);A=np.column_stack([X[k],ctl[k]]).astype(float);mu,sd=A.mean(0),A.std(0)+1e-9;Z=(A-mu)/sd;Y=y[k].astype(float);w=np.zeros(Z.shape[1]);b=np.log(Y.mean()/(1-Y.mean()));lr=1.
    for _ in range(it):
        p=1/(1+np.exp(-(Z@w+b)));g=p-Y;w-=lr*(Z.T@g/len(Y)+1e-4*w);b-=lr*g.mean();w[:-1]=np.maximum(w[:-1],0)
    return (w/sd)[:-1]
def tab(nm,sc,per,Q,cols):
    for q in per:
        s=sc[per[q]];o=[]
        for a,b in((0,20),(20,40),(40,60),(60,80),(80,90),(90,95),(95,101)):
            k=(s>=a)&(s<b);o.append(f"{a}~{b}:"+(" n%d "%k.sum())+" ".join(f"{c}{np.nanmean(v[per[q]][k])*100:.1f}" for c,v in cols.items()) if k.sum()>200 else f"{a}~{b}: n{k.sum()}")
        print(f"SC {nm}|{q}| "+" | ".join(o))

CFG={}
def work(a):
    k,d=a;m=CFG["m"];lim=CFG["lim"];cut=CFG["cut"]
    try:
        o,h,l,c,v=(d[x].to_numpy(float) for x in("open","high","low","close","volume"));n=len(c);T,_=supertrend(h,l,c);W,M=done(d,"W-SUN"),done(d,"M");on=(T==1)&(W==1)&(M==1);age,gain,st=S.signal_age(on,c)
        b,s,dv,ln=S.ind40(d);GD=np.column_stack([b[:,S._pos(S.BUY,g)].mean(1) for g in S.BUY]+[s[:,S._pos(S.SELL,g)].mean(1) for g in S.SELL])
        a14=rma(true_range(h,l,c),14)/c;liq=(d["close"]*d["volume"]).rolling(20).mean().to_numpy()>=lim;liq[:CFG["w0"]]=False
        f20=np.full(n,np.nan);f20[:-21]=o[21:]/o[1:-20]-1;f60=np.full(n,np.nan);f60[:-61]=o[61:]/o[1:-60]-1;lo=pd.Series(l)[::-1].rolling(20).min()[::-1].to_numpy();dd=np.full(n,np.nan);dd[:-1]=lo[1:]/o[1:]-1;tc=touch(o,h,l,.1,.1,40)
        rw,rm=S.rsi_htf(d,"W-SUN"),S.rsi_htf(d,"M");q=np.diff(c,prepend=c[0]);rd=100-100/(1+rma(np.clip(q,0,None),14)/np.maximum(rma(np.clip(-q,0,None),14),1e-12))
        u=liq&np.isfinite(f20)&np.isfinite(dd)&np.isfinite(a14)
        R=pd.DataFrame(dict(rd=rd[u],rw=rw[u],rm=rm[u],f20=f20[u],f60=f60[u],dd=dd[u],tc=tc[u],atr=a14[u]),dtype=np.float32);R["on"]=on[u];R["dt"]=d.index[u]
        # 진행 중인 주·월봉까지 넣은 40개 지표 (며칠 간격으로 표본)
        HF={}
        for t,per in(("W","W-SUN"),("M","M")):
            lab=d.index.to_period(per);X=d.groupby(lab).agg({**AGG,"volume":"sum"});pos=X.index.get_indexer(lab);g=d.groupby(lab);HF[t]=({x:X[x].to_numpy(float) for x in X},pos,g["open"].transform("first").to_numpy(),g["high"].cummax().to_numpy(),g["low"].cummin().to_numpy(),g["volume"].cumsum().to_numpy())
        def htf(t,i):
            X,pos,O,Hh,Ll,V=HF[t];p=pos[i];z=max(0,p-129)
            return S.last_groups({"open":np.r_[X["open"][z:p],O[i]],"high":np.r_[X["high"][z:p],Hh[i]],"low":np.r_[X["low"][z:p],Ll[i]],"close":np.r_[X["close"][z:p],c[i]],"volume":np.r_[X["volume"][z:p],V[i]]})
        Q=[]
        if CFG["samp"](k):
            for i in np.where(u)[0][::CFG["step"]]:
                gw,gm=htf("W",i),htf("M",i);gb=S.blend(GD[i],gw,gm);by,se=S.raw_scores(gb,on[i],age[i],gain[i] if on[i] else 0,dv[i]);nn=np.full(7,np.nan)
                Q.append((d.index[i],on[i],age[i],gain[i] if on[i] else 0,dv[i],a14[i],f20[i],f60[i],dd[i],tc[i],by,se,*GD[i],*(nn if gw is None else gw),*(nn if gm is None else gm)))
        # 예약 매도 시험용 근사 점수: 주·월은 마감된 봉
        def asof(t):
            X,pos,*_=HF[t]
            if len(X["close"])<S.MIN_BARS: return None
            bb,ss,_,_=S.ind40(X);G=np.column_stack([bb[:,S._pos(S.BUY,g)].mean(1) for g in S.BUY]+[ss[:,S._pos(S.SELL,g)].mean(1) for g in S.SELL]);last=np.r_[pos[1:]!=pos[:-1],False];z=np.where(last,pos,pos-1);G=G[np.maximum(z,0)];G[z<S.MIN_BARS]=np.nan;return G
        GW,GM=asof("W"),asof("M");w=[(GD,1)]+[(x,y) for x,y in((GW,2),(GM,3)) if x is not None];num=sum(np.nan_to_num(x)*y for x,y in w);den=sum(np.isfinite(x)*y for x,y in w);G=num/den
        far=np.clip(np.nan_to_num(dv)/.5,0,1);up=np.where(on,np.clip(np.nan_to_num(gain),0,1),0);P=S.P_SELL;sc=P["과열"]*G[:,5]+P["이격"]*far+P["상승"]*up+P["둔화"]*G[:,6]+P["이탈"]*G[:,4]
        code,t1,t2,iv,*_=S.waves(d);EV=[];TR=[];new=np.where(on&~np.r_[False,on[:-1]])[0];new=new[(new>CFG["w0"])&(new<n-2)]
        for wh,L in(("전체",np.where(liq&(code!=np.r_[0,code[:-1]]))[0]),("매수신호날",new)):
            for i in L:
                if liq[i] and 0<code[i]<6 and np.isfinite(t1[i]) and i+2<n:
                    for tn,t in(("T1",t1[i]),("T2",t2[i])):
                        x,j=hit(o,h,l,i,t,iv[i],120)
                        if x<8: p=o[i+1];EV.append((code[i],tn,x,j,(p-iv[i])/(t-iv[i]),t/p-1,iv[i]/p-1,d.index[i]<cut,wh))
        CD=[code[i] for i in new if liq[i]]
        for i in new:
            if not liq[i] or CFG["qs"] is None: continue
            for rn in PL:
                p=o[i+1];left=1.;cash=0.;hi=p;cu=False;pend=0.;T=t1[i] if "T1" in rn else t2[i] if "T2" in rn else np.nan;lv=95 if "95" in rn else 90 if "90" in rn else 80
                for j in range(i+1,n):
                    if pend: cash+=pend*o[j]/p;left-=pend;pend=0.
                    if left<1e-9: break
                    if T==T and T>p*1.01 and not cu and h[j]>=T: q_=left if "전량" in rn else .5;cash+=q_*max(o[j],T)/p;left-=q_;cu=True
                    if left<1e-9: break
                    hi=max(hi,c[j])
                    if j==n-1: cash+=left*c[j]/p;left=0;break
                    kx=W[j]==-1 or c[j]<.9*p or (hi>=2*p and c[j]<.75*hi)
                    if "점수" in rn:
                        if sc[j]>=CFG["qs"][lv] and c[j]>p:
                            if "전량" in rn: kx=True
                            elif "추적선" in rn: cu=True
                            elif not cu: pend=.5;cu=True
                        if "추적선" in rn and cu and c[j]<ln[j]: kx=True
                    if kx: pend=left
                TR.append((rn,cash-1-CFG["fee"],j-i,0<code[i]<6,d.index[i]<cut))
        return R,Q,EV,TR,CD,sc[u][::20].astype(np.float32)
    except Exception as ex: return repr(ex)[:300]
PL=("지금 규칙","T1 전량 예약","T1 절반 예약","T2 전량 예약","T2 절반 예약","점수80 절반","점수90 절반","점수95 절반","점수95 전량","점수90이면 추적선","점수95이면 추적선")
def main():
    import multiprocessing as mp,zlib
    m=sys.argv[1];H=load(m);log(m,len(H));cut=pd.Timestamp("2023-01-01") if m!="crypto" else pd.Timestamp("2024-06-01")
    mod={"kr":3,"us":3,"crypto":1}[m];CFG.update(m=m,lim={"kr":1e9,"us":1e7,"crypto":1e6}[m],cut=cut,w0=260 if m!="crypto" else 210,fee=B.FEE[m],step=10 if m!="crypto" else 5,samp=lambda k:zlib.crc32(k.encode())%mod==0,qs=None)
    a0=next(iter(H.items()));r0=work(a0);print("첫 종목",r0 if isinstance(r0,str) else "ok")
    q0=list(H.items())[::max(1,len(H)//160)]
    with mp.get_context("fork").Pool(4) as pool: z=np.concatenate([x[5] for x in pool.map(work,q0) if not isinstance(x,str)])
    CFG["qs"]={k:float(np.nanquantile(z,k/100)) for k in(80,90,95)};print("QS",CFG["qs"])
    with mp.get_context("fork").Pool(4) as pool: Z=pool.map(work,list(H.items()),chunksize=8)
    er=[z for z in Z if isinstance(z,str)];print("ERR",len(er),er[:3]);Z=[z for z in Z if not isinstance(z,str)];log("계산 끝",len(Z))
    D=pd.concat([z[0] for z in Z],ignore_index=True);D["ex"]=D.f20.clip(-1,D.f20.quantile(.999))-D.groupby("dt").f20.transform(lambda x:x.clip(-1,3).mean());D["bad"]=(D.dd<=-.1).astype(np.float32);D["badv"]=(D.dd<=-3*D.atr).astype(np.float32);D["win"]=(D.tc>0).astype(np.float32).where(D.tc.notna()&(D.tc!=0))
    print("DATA",m,len(D),"-10%확률",round(D.bad.mean()*100,1),"먼저+10%",round(D.win.mean()*100,1),"신호",round(D.on.mean()*100,1))
    for nm,g in(("신호종목",D[D.on]),("전체",D)):
        for lab,q in(("일봉70↑",g.rd>=70),("주봉70↑",g.rw>=70),("월봉70↑",g.rm>=70),("일봉만",(g.rd>=70)&(g.rw<70)&(g.rm<70)),("주봉만",(g.rd<70)&(g.rw>=70)&(g.rm<70)),("월봉만",(g.rd<70)&(g.rw<70)&(g.rm>=70)),("일·주만",(g.rd>=70)&(g.rw>=70)&(g.rm<70)),("일·주·월 모두",(g.rd>=70)&(g.rw>=70)&(g.rm>=70)),("모두 아님",(g.rd<70)&(g.rw<70)&(g.rm<70)),("일봉80↑",g.rd>=80),("주봉80↑",g.rw>=80),("월봉80↑",g.rm>=80),("일봉30↓",g.rd<=30),("주봉30↓",g.rw<=30),("월봉40↓",g.rm<=40)):
            z=g[q]
            if len(z)>200: e=z.groupby("dt").ex.mean();mo=e.groupby(e.index.to_period("M")).mean();print(f"RSI {m}|{nm}|{lab}| n={len(z)} 시장대비20일{z.ex.mean()*100:+.2f}(t{mo.mean()/(mo.std()/np.sqrt(len(mo))):+.1f}) 60일{z.f60.mean()*100:+.1f} -10%확률{z.bad.mean()*100:.0f} 변동감안{z.badv.mean()*100:.0f} 먼저+10%{z.win.mean()*100:.0f} | 앞{z.ex[z.dt<cut].mean()*100:+.2f} 뒤{z.ex[z.dt>=cut].mean()*100:+.2f}")
    mk=D.groupby("dt").f20.apply(lambda x:x.clip(-1,3).mean());cols_=["dt","on","age","gain","dv","atr","f20","f60","dd","tc","buy","sell"]+[t+g for t in "DWM" for g in S.GN]
    Q=pd.DataFrame([x for z in Z for x in z[1]],columns=cols_);Q["ex"]=Q.f20.clip(-1,1.5)-Q.dt.map(mk);Q["bad"]=(Q.dd<=-.1)*1.;Q["badv"]=(Q.dd<=-3*Q.atr)*1.;Q["win"]=(Q.tc>0).astype(float).where(Q.tc.notna()&(Q.tc!=0));pre=(Q.dt<cut).to_numpy();per={"앞":pre,"뒤":~pre};print("SAMPLE",m,len(Q),Q[["buy","sell"]].describe().round(1).to_dict())
    cols={"초과":Q.ex.to_numpy(),"-10%":Q.bad.to_numpy(),"변동감안":Q.badv.to_numpy(),"먼저+10":Q.win.to_numpy()}
    # 봉별 묶음의 힘 (변동성 통제)
    for side,g,y in(("매도(-10%)",S.GN[4:],Q.bad),("매수(먼저+10%)",S.GN,Q.win)):
        F=[t+x for t in "DWM" for x in g];X=Q[F+["on","dv","gain"]].fillna(0).astype(float);X["dv"]=X.dv.clip(0,.5)*2;X["gain"]=X.gain.clip(0,1);X["신선"]=np.where(Q.on,np.exp(-Q.age.clip(lower=0)/10),0);ok=pre&y.notna().to_numpy();w=fit(X.to_numpy()[ok],y.to_numpy()[ok],Q.atr.to_numpy()[ok]);print("FIT",m,side,{k:round(float(v),2) for k,v in zip(X,w) if v>.03})
        raw=X.to_numpy()@w;e=np.quantile(raw[pre],np.linspace(0,1,101));tab(f"{m} {side} 데이터적합",np.searchsorted(e[1:-1],raw,"right")*100/99,per,None,cols)
    for side in("sell","buy"):
        raw=Q[side].to_numpy();e=np.quantile(raw,np.linspace(0,1,101));print("QT",m,side,[round(float(x),2) for x in e])
        sc=np.searchsorted(e[1:-1],raw,"right")*100/99
        for nm,s_ in(("전체",sc),("신호종목",np.where(Q.on,sc,-1))): tab(f"{m} {side} {nm}",s_,per,None,cols)
        tab(f"{m} {side} 원점수",raw,per,None,cols)
    E=pd.DataFrame([x for z in Z for x in z[2]],columns=["code","t","x","j","p0","up","dn","pre","where"])
    for (wh,cd,t),z in E.groupby(["where","code","t"]):
        if len(z)>30: print(f"WAVE {m}|{wh}|{cd}파|{t}| n={len(z)} 도달{(z.x==1).mean()*100:.0f}% 무효{(z.x==-1).mean()*100:.0f}% 미결{(z.x==0).mean()*100:.0f}% | 결판중 도달{(z.x[z.x!=0]==1).mean()*100:.0f}% 우연{z.p0[z.x!=0].mean()*100:.0f}% | 목표{z.up.median()*100:+.0f}% 무효선{z.dn.median()*100:+.0f}% 도달봉{z.j[z.x==1].median()} | 앞{(z.x[z.pre]==1).mean()*100:.0f} 뒤{(z.x[~z.pre]==1).mean()*100:.0f}")
    cd=pd.Series([x for z in Z for x in z[4]]);print("CODE",m,"매수신호날 파동",cd.value_counts(normalize=True).round(3).to_dict(),len(cd))
    P=pd.DataFrame([x for z in Z for x in z[3]],columns=["rn","r","k","wv","pre"])
    for rn,z in P.groupby("rn",sort=False): r=z.r;print(f"PLAN {m}|{rn}| n={len(z)} 승{(r>0).mean()*100:.1f} 평균{r.mean()*100:+.2f} 중앙{r.median()*100:+.2f} PF{r[r>0].sum()/-r[r<=0].sum():.2f} 보유{z.k.mean():.0f} | 앞{r[z.pre].mean()*100:+.2f} 뒤{r[~z.pre].mean()*100:+.2f} | 파동있는것만 평균{r[z.wv].mean()*100:+.2f}")
if __name__=="__main__": main()
