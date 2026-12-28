import glob,numpy as np,pandas as pd,theory as TH
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True)
for m,D in A.groupby("m"):
    D=D.copy();g=D.groupby("dt");cut=pd.Timestamp("2024-06-01" if m=="crypto" else "2023-01-01")
    D["x"]=(D.f60-g.f60.transform("mean"))*100;D["x2"]=(D.f20-g.f20.transform("mean"))*100
    def row(nm,Z):
        Z=Z[Z.x.notna()]
        if len(Z)<150: return
        q=Z.groupby("dt").x.mean();q=q.groupby(q.index.to_period("Q")).mean();p=Z.dt<cut
        print(f"T {m}|{nm}|n{len(Z)}|60일{Z.x.mean():+.2f} 앞{Z.x[p].mean():+.2f} 뒤{Z.x[~p].mean():+.2f} t{q.mean()/(q.std()/len(q)**.5):+.1f}|20일{Z.x2.mean():+.2f}|위험{(Z.dd<=-.1).mean()*100:.0f}|규칙{Z.rr.mean()*100:+.1f}|오른비율{(Z.f60>0).mean()*100:.0f}|평균{Z.f60.mean()*100:+.1f}")
    for gn,E in(("전체",D[D.smp]),("신호",D[D.st])):
        row(f"{gn}|기준",E)
        for i,k in enumerate(TH.KEYS):
            for v in(1,0,-1): row(f"{gn}|{k}|{v:+d}",E[E[f"j{i}"]==v])
        for j,k in enumerate(("캔들","패턴","단계","와이코프")):
            for v in sorted(E[f"c{j}"].dropna().unique()):
                if v: row(f"{gn}|번호 {k}|{v:.0f}",E[E[f"c{j}"]==v])
        s=E[[f"j{i}" for i in range(9)]].sum(axis=1)
        for a,b in((-9,-3),(-3,0),(0,2),(2,4),(4,9)): row(f"{gn}|합계|{a}~{b}",E[(s>=a)&(s<b+(b==9))])
