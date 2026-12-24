import glob,numpy as np,pandas as pd
D=pd.concat([pd.read_pickle(f).assign(nm=lambda x:x.nm.astype(str)) for f in glob.glob("g/*/out.pkl")]);print(D.groupby("m").size().to_dict(),len(glob.glob("g/*/out.pkl")))
def acct(z,slots=10,seeds=12):
    """10칸으로 나눠 신호 난 순서대로(같은 날이면 무작위) 사고, 판 날 정산. 연 수익과 정산 기준 낙폭 중앙값"""
    if len(z)<30: return np.nan,np.nan,np.nan
    a=z.a.to_numpy();b=z.b.to_numpy();r=z.r.to_numpy();yr=(b.max()-a.min())/np.timedelta64(365,"D");out=[]
    for sd in range(seeds):
        g=np.random.default_rng(sd);o=np.lexsort((g.random(len(a)),a));eq=1.;act=[];pk=1.;dd=0.
        for i in o:
            if act:
                act.sort()
                while act and act[0][0]<=a[i]: _,w,q=act.pop(0);eq+=w*q;pk=max(pk,eq);dd=min(dd,eq/pk-1)
            if len(act)<slots: act.append((b[i],eq/slots,r[i]))
        for _,w,q in sorted(act): eq+=w*q;pk=max(pk,eq);dd=min(dd,eq/pk-1)
        out.append((max(eq,1e-6)**(1/yr)-1,dd))
    o=np.array(out)*100;return np.median(o[:,0]),o[:,0].min(),np.median(o[:,1])

for m,g in D.groupby("m"):
    cut=np.datetime64("2023-01-01" if m!="crypto" else "2024-06-01")
    for nm,z in g.groupby("nm"):
        r=z.r;p=z.a.to_numpy()<cut;A=acct(z);e=r-z.x
        se=lambda q:q.groupby(z.a.dt.to_period("M")).mean().std()/max(z.a.dt.to_period("M").nunique(),1)**.5*100
        print(f"G {m}|{nm}|n={len(z)}|승={(r>0).mean()*100:.1f}|평균={r.mean()*100:.2f}|중앙={r.median()*100:.1f}|보유={z.k.mean():.0f}|앞={r[p].mean()*100:.2f}|뒤={r[~p].mean()*100:.2f}|앞n={p.sum()}|초과={e.mean()*100:.2f}|앞초과={e[p].mean()*100:.2f}|뒤초과={e[~p].mean()*100:.2f}|오차={se(r):.2f}|상위1제외={r[r<r.quantile(.99)].mean()*100:.2f}|연={A[0]:.1f}|낙폭={A[2]:.0f}")
C=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/cal.pkl")])
for m,g in C.groupby("m"): print(f"C {m}|n={len(g)}|매수분포 {np.histogram(g.by,[0,30,40,50,60,70,80,90,101])[0].tolist()}|매도분포 {np.histogram(g.se,[0,30,50,60,70,80,90,95,101])[0].tolist()}")
