import glob,pandas as pd,numpy as np
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True)
for c in A.columns:
    if c not in("dt","k","m"): A[c]=pd.to_numeric(A[c],errors="coerce").astype("float32")
P=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/px.pkl")],ignore_index=True).drop_duplicates(["m","k","dt"])
A.to_pickle("rows.pkl",compression="xz");P.to_pickle("base.pkl",compression="xz");print("ROWS",len(A),len(P),A.groupby("m").dt.agg(["min","max","nunique"]).to_string(),P.groupby("m").k.nunique().to_dict())
