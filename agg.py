import glob,pandas as pd
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/outm.pkl")],ignore_index=True);g=A.groupby(["m","dt"]);A["rp"]=g.rs.rank(pct=True)*98+1;A["uni"]=g.ret.transform("mean");A["un"]=g.ret.transform("size")
A[A.st|(A.k=="053800")].reset_index(drop=True).to_pickle("m.pkl",compression="xz");print("ROWS",len(A),(A.k=="053800").sum())
