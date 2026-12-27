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
    R=raw(D);sm=D.smp&D.s2.notna();Q={k:[round(float(x),1) for x in np.quantile(R[k][sm],np.linspace(0,1,101))] for k in R};Q["by0"],Q["se0"]=OLD_QT[m]["buy"],OLD_QT[m]["sell"]
    for k in("by1","by2","by3","by4","se1","se2","se3","se4"): print("QT",m,k,Q[k])
    for b,s,n in(("by0","se0",0),("by1","se1",1),("by2","se1",2),("by1","se2",3),("by3","se3",5),("by4","se4",6)): D[f"B{n}"],D[f"S{n}"]=fin(m,D,R,b,s,Q)
    U=g[["f20","f60","dd"]].mean();U["risk"]=D.assign(z=D.dd<=-.1).groupby("dt").z.mean()
    # 매도 점수 구간별 위험(표본 = 전체 종목)
    s_=D[sm&D.dd.notna()]
    for n in(0,1,3,5,6):
        print(f"RISK {m}|S{n}| 평균{(s_.dd<=-.1).mean()*100:.0f} |"+" ".join(f"{a}~{b}:{(z.dd<=-.1).mean()*100:.0f}/{(z.f20-z.dt.map(U.f20)).mean()*100:+.1f}(n{len(z)})" for a,b in((0,20),(20,50),(50,80),(80,90),(90,95),(95,101)) for z in[s_[(s_[f"S{n}"]>=a)&(s_[f"S{n}"]<b)]]))
    # 매수 점수 구간별 성적(추세 모두 매수)
    e_=D[D.st&D.f60.notna()]
    for n in(0,1,2,5,6):
        print(f"BUY {m}|B{n}|"+" ".join(f"{a}~{b}:{(z.f20-z.dt.map(U.f20)).mean()*100:+.1f}/{(z.f60-z.dt.map(U.f60)).mean()*100:+.1f}/규칙{z.rr.mean()*100:+.1f}/위험{(z.dd<=-.1).mean()*100:.0f}(n{len(z)})" for a,b in((0,20),(20,40),(40,60),(60,80),(80,90),(90,101)) for z in[e_[(e_[f"B{n}"]>=a)&(e_[f"B{n}"]<b)]]))
    for c in(1,2,3,4,5,6,11,12,13,0):
        z=e_[e_.wv.fillna(0)==c];y=s_[s_.wv.fillna(0)==c]
        if len(z)>150: print(f"WV {m}|{c}|신호종목 초과60 앞{(z.f60-z.dt.map(U.f60))[z.dt<cut].mean()*100:+.2f} 뒤{(z.f60-z.dt.map(U.f60))[z.dt>=cut].mean()*100:+.2f} 규칙{z.rr.mean()*100:+.1f} 위험{(z.dd<=-.1).mean()*100:.0f} n{len(z)}|전체종목 초과60 {(y.f60-y.dt.map(U.f60)).mean()*100:+.2f} 위험{(y.dd<=-.1).mean()*100:.0f} n{len(y)}")
    for k in("btg","stg"):
        for X,nm in((e_,"신호"),(s_,"전체")):
            q=R[k][X.index];print(f"TG {m}|{k}|{nm}|"+" ".join(f"{a}:{(X.f60-X.dt.map(U.f60))[j].mean()*100:+.2f}/위험{(X.dd[j]<=-.1).mean()*100:.0f}(n{j.sum()})" for a,j in(("0",q<=.01),("~.33",(q>.01)&(q<=.33)),("~.66",(q>.33)&(q<=.66)),("~.99",(q>.66)&(q<.99)),("1",q>=.99))))
    # 총점(회사 빼고 90 → 100)
    E=D[(D.sd==1)&(D.sw==1)&D.wv.notna()].copy();P={}
    P["추세"]=5+6+9*(E.sm==1);P["SQZ"]=4*(E.cd==2)+5*(E.cw==2)+6*(E.cm==2)
    if m=="us": P["강도"]=np.select([E.rp>=90,E.rp>=80,E.rp>=70],[15,10,5],0)
    else: x=-(E.hi if m=="kr" else E.h9)*100;P["강도"]=np.select([x<=5,x<=10,x<=20],[15,10,5],0)
    P["과열"]=np.select([E.S1<50,E.S1<70,E.S1<80,E.S1<90],[15,11,7,3],0);x=E.age.fillna(999);y=E.dv*100;P["시점"]=np.select([x<=10,x<=20],[6,3],0)+np.select([(y>=0)&(y<=5),(y>5)&(y<=10)],[4,2],0)
    P["거래량"]=np.select([E.vr>=1.5,E.vr>=1],[5,3],0);E["t2"]=E.t2.where(E.wv.isin([1,2,3,4,5,12]));u=E.t2.fillna(0)*100;r=(E.t2.clip(lower=0)/E.lo.clip(upper=.1)).fillna(0);P["차액"]=np.select([u>=20,u>=10],[2,1],0)+np.select([r>=2,r>=1],[3,1],0);P["파동"]=np.select([E.wv==3,E.wv.isin([1,2,4,5])],[5,2],0)
    P=pd.DataFrame(P,index=E.index);E["T"]=P.sum(axis=1)/90*100;E["TN"]=P.drop(columns=["차액","파동"]).sum(axis=1)/80*100;E["T"]-=E.S1/1e4;E["TN"]-=E.S1/1e4
    E["hp"]=E.hi if m=="kr" else E.h9
    n9=E.S1<90
    for c in P: # 항목별 힘: 상위 vs 하위
        z=E[n9&E.f60.notna()];hi=P[c][z.index]>=P[c][z.index].quantile(.7);lo=P[c][z.index]<=P[c][z.index].quantile(.3);x=(z.f60-z.dt.map(U.f60))*100;w=z.dt<cut;print(f"ITEM {m}|{c}| 높음{x[hi].mean():+.2f} 낮음{x[lo].mean():+.2f} | 앞 {x[hi&w].mean()-x[lo&w].mean():+.2f} 뒤 {x[hi&~w].mean()-x[lo&~w].mean():+.2f} | 위험 {(z.dd[hi]<=-.1).mean()*100:.0f}/{(z.dd[lo]<=-.1).mean()*100:.0f}")
    z=E[n9&E.f60.notna()];x=(z.f60-z.dt.map(U.f60))*100
    print(f"BAND {m}|"+" ".join(f"{a}~{b}:{x[k].mean():+.2f}/규칙{z.rr[k].mean()*100:+.1f}/위험{(z.dd[k]<=-.1).mean()*100:.0f}(n{k.sum()})" for a,b in((0,40),(40,50),(50,60),(60,70),(70,80),(80,101)) for k in[(z["T"]>=a)&(z["T"]<b)]))
    st=E.st;V={"지금(옛 점수)":(E[st&(E.S0<(80 if m=="crypto" else 95))],None),"지금(새 점수)":(E[st&(E.S1<(80 if m=="crypto" else 95))],None)}
    cur=lambda n:(E[f"B{n}"]+E.rp) if m=="us" else E.hp
    V={k:(x,cur(0 if "옛" in k else 1)) for k,(x,_) in V.items()}
    for n,q in((5,"파동20%"),(6,"파동30%")): V[f"지금 순위({q} 점수)"]=(E[st&(E[f"S{n}"]<(80 if m=="crypto" else 95))],cur(n));V[f"매수점수({q})"]=(E[st&(E[f"S{n}"]<95)],E[f"B{n}"])
    V["매수점수(옛)"]=(E[st&(E.S0<95)],E.B0);V["매수점수(새)"]=(E[st&(E.S1<95)],E.B1)
    V["지금 순위·매도90미만"]=(E[st&n9],cur(1))
    if m=="us": V["지금(SQZ15)"]=(E[st&(E.S2<95)],cur(2))
    V.update({"총점":(E[n9],E["T"]),"총점70↑":(E[n9&(E["T"]>=70)],E["T"]),"총점·추세3개":(E[n9&st],E["T"]),"총점70↑·추세3개":(E[n9&st&(E["T"]>=70)],E["T"]),"파동뺀총점":(E[n9],E.TN),"파동뺀총점70↑·추세3개":(E[n9&st&(E.TN>=70)],E.TN),"총점+지금순위":(E[n9&st],E["T"].groupby(E.dt).rank(pct=True)+cur(1).groupby(E.dt).rank(pct=True)),"무작위":(E[st&n9],pd.Series(np.random.default_rng(0).random(len(E)),E.index))})
    for nm,(X,kv) in V.items():
        Y=X.assign(q=kv.reindex(X.index)).sort_values("q",ascending=False,kind="stable").groupby("dt").head(5)
        if len(Y)<60: print("G",m,nm,"표본부족",len(Y));continue
        G=Y.groupby("dt")[["f20","f60","rr"]].mean().join(U,rsuffix="u");h=G.index<cut;e=lambda c:((G[c]-G[c+"u"])*100);w=e("f60").dropna();q=w.groupby(w.index.to_period("Q")).mean();t=q.mean()/(q.std()/len(q)**.5)
        print(f"G {m}|{nm}|주{G.shape[0]} n={len(Y)}|60일={Y.f60.mean()*100:.2f} 시장={G.f60u.mean()*100:.2f} 초과={e('f60').mean():.2f} 앞={e('f60')[h].mean():.2f} 뒤={e('f60')[~h].mean():.2f} t={t:.1f}|초과20 앞{e('f20')[h].mean():.2f} 뒤{e('f20')[~h].mean():.2f}|위험={(Y.dd<=-.1).mean()*100:.0f}/{G.risk.mean()*100:.0f}|중앙={Y.f60.median()*100:.2f}|규칙={Y.rr.mean()*100:.2f}")
