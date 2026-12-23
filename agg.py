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
    cut=np.datetime64("2023-01-01" if m!="crypto" else "2024-06-01");R=[]
    for nm,z in g.groupby("nm"):
        r=z.r;p=z.a.to_numpy()<cut;A=acct(z);A1=acct(z[p]);A2=acct(z[~p]);R.append((nm,len(z),(r>0).mean()*100,r.mean()*100,r.median()*100,r[r>0].sum()/max(-r[r<=0].sum(),1e-9),z.k.mean(),r[p].mean()*100,r[~p].mean()*100,*A,A1[0],A2[0]))
    T=pd.DataFrame(R,columns="nm n 승 평균 중앙 PF 보유 앞 뒤 연 연최저 낙폭 앞연 뒤연".split()).sort_values("앞연",ascending=False)
    for x in T.itertuples(index=False): print(f"G {m}|{x.nm}| n={x.n} 승{x.승:.1f} 평균{x.평균:+.2f} 중앙{x.중앙:+.1f} PF{x.PF:.2f} 보유{x.보유:.0f} 앞{x.앞:+.2f} 뒤{x.뒤:+.2f} | 계좌 연{x.연:+.1f}(최저{x.연최저:+.1f}) 낙폭{x.낙폭:.0f} 앞{x.앞연:+.1f} 뒤{x.뒤연:+.1f}")

C=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/cal.pkl")])
for m,g in C.groupby("m"):
    cut=pd.Timestamp("2023-01-01" if m!="crypto" else "2024-06-01");g["ex"]=g.f20.clip(-1,1.5)-g.groupby("dt").f20.transform(lambda x:x.clip(-1,1.5).mean())
    for q,nm in(("by","매수"),("se","매도")):
        for a,b in((0,20),(20,40),(40,50),(50,60),(60,70),(70,80),(80,90),(90,95),(95,100.1)):
            z=g[(g[q]>=a)&(g[q]<b)]
            if len(z)>100: p=z.dt<cut;print(f"C {m}|{nm} {a}~{b:.0f}| n={len(z)} 비율{len(z)/len(g)*100:.1f}% 시장대비{z.ex.mean()*100:+.2f} (앞{z.ex[p].mean()*100:+.2f} 뒤{z.ex[~p].mean()*100:+.2f}) 오른비율{(z.f20>0).mean()*100:.0f}% -10%확률{(z.dd<=-.1).mean()*100:.0f}% (앞{(z.dd[p]<=-.1).mean()*100:.0f} 뒤{(z.dd[~p]<=-.1).mean()*100:.0f}) 신호{z.on.mean()*100:.0f}%")
