import glob,pandas as pd
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True);g=A.groupby(["m","dt"]);A["rp"]=g.rs.rank(pct=True)*98+1;A["uni"]=g.ret.transform("mean");A["un"]=g.ret.transform("size")
print("END",A.groupby("m").end.agg(lambda x:x.value_counts().head(3).to_dict()).to_dict());A[A.st].reset_index(drop=True).to_pickle("rows.pkl",compression="xz");print("ROWS",A.st.sum())
