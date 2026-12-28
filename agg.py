import glob,numpy as np,pandas as pd
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/outm.pkl")],ignore_index=True);g=A.groupby(["m","dt"]);A["rp"]=g.rs.rank(pct=True)*98+1;A["uni"]=g.ret.transform("mean")
A[((A.sd==1)&(A.sw==1)|(A.k=="053800"))&(A.dt<="2026-11-30")].reset_index(drop=True).to_pickle("m.pkl",compression="xz")
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True);O=[]
for m,D in A.groupby("m"):
    D=D.copy();g=D.groupby("dt");D["rp"]=g.rs.rank(pct=True)*98+1
    for c in("f20","f60"): D["u"+c]=g[c].transform("mean")
    D["ur"]=D.assign(z=(D.dd<=-.1)*1.).groupby("dt").z.transform("mean");O.append(D[D.nb.notna()&(D.sd==1)&(D.sw==1)])
D=pd.concat(O,ignore_index=True)
for c in D.select_dtypes("float64"): D[c]=D[c].astype("float32")
D["k"]=D.k.astype("category");D.to_pickle("rows.pkl",compression="xz");print("ROWS",len(D),len(A))
