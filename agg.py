import glob,numpy as np,pandas as pd,score as S
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True)
O=[]
for m,D in A.groupby("m"):
    D=D.copy();g=D.groupby("dt");D["rp"]=g.rs.rank(pct=True)*98+1
    for c in("f20","f60"): D["u"+c]=g[c].transform("mean")
    D["ur"]=D.assign(z=(D.dd<=-.1)*1.).groupby("dt").z.transform("mean")
    k=D.nb.notna()&D.st;D=D[k];b,s=S.final_scores(D.nb.to_numpy(),D.ns.to_numpy(),D.on.to_numpy(),D.age.fillna(0).to_numpy(),m);D["B"],D["S"]=b,s;O.append(D)
D=pd.concat(O,ignore_index=True)[["m","dt","k","on","age","gain","dv","hi","h9","vr","up","s2","b2","wv","t2","lo","cw","cm","cd","nb","ns","B","S","rp","rs","f20","f60","uf20","uf60","ur","dd","rr","kk"]]
for c in D.select_dtypes("float64"): D[c]=D[c].astype("float32")
D["k"]=D.k.astype("category");D.to_pickle("rows.pkl",compression="xz");print("ROWS",len(D))
