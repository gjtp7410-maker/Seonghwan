import glob,numpy as np,pandas as pd,score as S
OLD_QT=S.QT
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True);A.to_pickle("all.pkl");print("X",A.groupby("m").agg(n=("k","size"),k=("k","nunique"),a=("dt","min"),b=("dt","max")).to_string())
def raw(D):
    on=D.on.astype(float);f=np.where(D.on,np.exp(-D.age.fillna(0).clip(lower=0)/10),0);far=(D.dv.fillna(0).clip(lower=0)/.5).clip(upper=1);up=np.where(D.on,D.gain.fillna(0).clip(0,1),0);cool=(1-D.s2-.5*far-.5*up).clip(lower=0)
    base=25*on+25*cool*np.where(D.on,1,.4);O={}
    O["by0"]=base+20*f+10*D.b1+5*(D.b2+3*D.b3)/4+10*D.b4+5*D.b5
    O["by1"]=base+20*f+10*D.b1+10*D.b2+5*D.b3+5*D.b5
    O["by2"]=base+15*f+10*D.b1+15*D.b2+5*D.b3+5*D.b5
    O["se0"]=45*D.s2+20*far+15*up+10*D.s3+10*D.s1
    O["se1"]=55*D.s2+20*far+15*up+10*D.s3
    O["se2"]=60*D.s2+25*far+15*up
    # 파동·목표 차액. c: 1~5 상승, 6 늘어난 상승, 11·12·13 하락 A·B·C, 0 셀 수 없음
    c=D.wv.fillna(0).astype(int);dn=c.isin([11,13]);upg=D.t2.where(~dn&(c!=0)&(c!=6));u=upg.clip(lower=0).fillna(0);lo=D.lo.fillna(.1).clip(.02,.1);rr=(u/lo)
    bw=c.map({3:1,1:.7,2:.6,4:.6,5:.3,12:.2,0:.3,6:.1,11:0,13:0});bt=.5*(u/.2).clip(upper=1)+.5*(rr/2).clip(upper=1)
    sw=c.map({3:.2,1:.2,2:.4,4:.4,5:.7,12:.7,0:.5,6:1,11:1,13:.8})
    st=pd.Series(np.where(dn,(-D.t2/.2).clip(0,1).fillna(.5),np.where(c==0,.5,np.where(c==6,1.,1-(u/.2).clip(upper=1)))),index=D.index)
    O["bwv"],O["btg"],O["swv"],O["stg"]=bw,bt,sw,st
    O["by3"]=20*on+15*f+20*cool*np.where(D.on,1,.4)+10*D.b1+10*D.b2+3*D.b3+2*D.b5+10*bw+10*bt
    O["by4"]=15*on+12*f+18*cool*np.where(D.on,1,.4)+10*D.b1+10*D.b2+3*D.b3+2*D.b5+15*bw+15*bt
    O["se3"]=45*D.s2+15*far+12*up+8*D.s3+10*sw+10*st
    O["se4"]=40*D.s2+12*far+10*up+8*D.s3+15*sw+15*st
    return pd.DataFrame(O,index=D.index)
def fin(m,D,R,b,s,Q):
    c=lambda x,e:np.where(np.isfinite(x),np.clip(np.searchsorted(np.asarray(e)[1:-1],np.round(x.fillna(0),1),"right")*100/99,0,100),np.nan);se=c(R[s],Q[s])
    return c(R[b],Q[b])*np.where(D.on,.6+.4*np.exp(-D.age.fillna(0)/15),.5)*(1-.7*np.clip((se-70)/30,0,1)),se
for m,D in A.groupby("m"):
    D=D.copy();g=D.groupby("dt");D["rp"]=g.rs.rank(pct=True)*98+1;cut=pd.Timestamp("2024-06-01" if m=="crypto" else "2023-01-01")
    R=raw(D);k=D.nb.notna();print("CHK",m,k.sum(),"차이",(R.by3-D.nb)[k].abs().max(),(R.se3-D.ns)[k].abs().max())
    on=D.on.to_numpy();b,s=S.final_scores(D.nb.fillna(0).to_numpy(),D.ns.fillna(0).to_numpy(),on,D.age.fillna(0).to_numpy(),m);D["B"],D["S"]=np.where(k,b,np.nan),np.where(k,s,np.nan)
    U=g[["f20","f60","dd"]].mean();U["risk"]=D.assign(z=D.dd<=-.1).groupby("dt").z.mean();s_=D[D.smp&k&D.dd.notna()]
    print(f"RISK {m} avg {(s_.dd<=-.1).mean()*100:.0f} "+str([[b,round(float((s_.dd[(s_.S>=a)&(s_.S<b)]<=-.1).mean()*100))] for a,b in zip((0,20,40,60,70,80,90,95),(20,40,60,70,80,90,95,101))]))
    E=D[D.st&k]
    for lim in(80,90,95,101):
        for nm,q in(("고점근접",E.hi),("고점90일",E.h9),("매수",E.B),("RS",E.rp),("매수+RS",E.B+E.rp),("2매수+RS",2*E.B+E.rp),("매수+고점순위",E.B+E.hi.groupby(E.dt).rank(pct=True)*100)):
            Y=E.assign(q=q)[E.S<lim].sort_values("q",ascending=False,kind="stable").groupby("dt").head(5);G=Y.groupby("dt")[["f20","f60"]].mean().join(U,rsuffix="u");e=(G.f60-G.f60u)*100;h=G.index<cut
            print(f"G {m}|{nm}|{lim}|{Y.f60.mean()*100:.1f}|초과 {e.mean():.2f} 앞 {e[h].mean():.2f} 뒤 {e[~h].mean():.2f}|위험 {(Y.dd<=-.1).mean()*100:.0f}/{G.risk.mean()*100:.0f}|중앙 {Y.f60.median()*100:.1f}|규칙 {Y.rr.mean()*100:.1f}")
    # 사고파는 점수 조합: 매수 점수 이상일 때 산 경우(추세 모두 매수)
    for lo in(0,50,60,70,80,90): z=E[E.B>=lo];print(f"IN {m}|매수{lo}↑|n{len(z)} 규칙 {z.rr.mean()*100:+.2f} 승 {(z.rr>0).mean()*100:.0f} 앞 {z.rr[z.dt<cut].mean()*100:+.2f} 뒤 {z.rr[z.dt>=cut].mean()*100:+.2f}")
