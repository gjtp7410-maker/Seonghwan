import glob,numpy as np,pandas as pd
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/outm.pkl")],ignore_index=True);g=A.groupby(["m","dt"]);A["rp"]=g.rs.rank(pct=True)*98+1;A["uni"]=g.ret.transform("mean");A["un"]=g.ret.transform("size");A["umed"]=g.ret.transform("median")
A[A.st].reset_index(drop=True).to_pickle("m.pkl",compression="xz")
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True);O=[]
for m,D in A.groupby("m"):
    D=D.copy();g=D.groupby("dt");D["rp"]=g.rs.rank(pct=True)*98+1
    for c in("f20","f60"): D["u"+c]=g[c].transform("mean")
    D["ur"]=D.assign(z=(D.dd<=-.1)*1.).groupby("dt").z.transform("mean");O.append(D[D.nb.notna()&(D.st|D.smp)])
D=pd.concat(O,ignore_index=True)
for c in D.select_dtypes("float64"): D[c]=D[c].astype("float32")
D["k"]=D.k.astype("category");D.to_pickle("rows.pkl",compression="xz");print("ROWS",len(D))
