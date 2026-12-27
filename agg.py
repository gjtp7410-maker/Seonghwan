import glob,numpy as np,pandas as pd
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True);print("X",A.groupby("m").agg(n=("k","size"),k=("k","nunique"),a=("dt","min"),b=("dt","max")).to_string())
for m,D in A.groupby("m"):
    D=D.copy();g=D.groupby("dt");D["rp"]=g.rs.rank(pct=True)*100;D["hp"]=g.hi.rank(pct=True)*100;cut=pd.Timestamp("2024-06-01" if m=="crypto" else "2023-01-01")
    U=g[["f20","f60","dd"]].mean();U["risk"]=D.assign(z=D.dd<=-.1).groupby("dt").z.mean()
    E=D[D.st&D.by.notna()];co=.5*E.by+.3*E.rp+.2*(100-E.se)
    V={"추세 전체 평균":(E,None),"무작위5":(E,pd.Series(np.random.default_rng(0).random(len(E)),E.index))}
    fil={"":E.se<=100,"과열95미만":E.se<95,"과열80미만":E.se<80}
    key={"매수점수":E.by,"RS":E.rp,"고점근접":E.hp,"과열낮음":-E.se,"합산":co,"매수+RS":E.by+E.rp,"신호최근":-E.age.fillna(999)}
    for fn,f in fil.items():
        for kn,kv in key.items(): V[f"{kn}|{fn or '제한없음'}"]=(E[f],kv)
    q=E.sq;V["RS|연초록3"]=(E[q],E.rp);V["매수점수|연초록3"]=(E[q],E.by);V["합산|연초록3"]=(E[q],co)
    for nm,(X,kv) in V.items():
        for upn in("전체","상승장만"):
            Y=X if upn=="전체" else X[X.up]
            if kv is not None: Y=Y.assign(q=kv.reindex(Y.index) if kv.index.is_unique else np.nan)
            if kv is not None: Y=Y.sort_values("q",ascending=False,kind="stable").groupby("dt").head(5)
            if len(Y)<60: continue
            P=Y.groupby("dt")[["f20","f60","rr"]].mean().join(U,rsuffix="u");h=P.index<cut
            e=lambda c:((P[c]-P[c+"u"])*100);w=e("f60").dropna();se=w.groupby(w.index.to_period("Q")).mean();t=se.mean()/(se.std()/len(se)**.5) if len(se)>3 else 0
            print(f"G {m}|{nm}|{upn}|n={len(Y)}|20일={Y.f20.mean()*100:.2f}|승20={(Y.f20>0).mean()*100:.0f}|초과20={e('f20').mean():.2f}|앞20={e('f20')[h].mean():.2f}|뒤20={e('f20')[~h].mean():.2f}|60일={Y.f60.mean()*100:.2f}|초과60={e('f60').mean():.2f}|앞60={e('f60')[h].mean():.2f}|뒤60={e('f60')[~h].mean():.2f}|t={t:.1f}|위험={(Y.dd<=-.1).mean()*100:.0f}|시장위험={P.risk.mean()*100:.0f}|규칙={Y.rr.mean()*100:.2f}|규칙승={(Y.rr>0).mean()*100:.0f}|규칙앞={Y[Y.dt<cut].rr.mean()*100:.2f}|규칙뒤={Y[Y.dt>=cut].rr.mean()*100:.2f}|중앙60={Y.f60.median()*100:.2f}")
