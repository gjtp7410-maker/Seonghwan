import glob,pandas as pd
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True);A["k"]=A.k.astype("category");A["m"]=A.m.astype("category")
I=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/px.pkl")],ignore_index=True).drop_duplicates(["m","k","dt"])
A.to_pickle("rows.pkl",compression="xz");I.to_pickle("base.pkl",compression="xz");print("ROWS",len(A),len(I),A.groupby("m",observed=True).dt.agg(["min","max"]).to_string(),A.groupby("m",observed=True).k.nunique().to_dict())
