import glob,sys,numpy as np,pandas as pd
A=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/out.pkl")],ignore_index=True)
for c in A.columns:
    if c in("dt","k","m"): continue
    A[c]=pd.to_numeric(A[c],errors="coerce").astype("float32") if A[c].dtype!=bool else A[c].astype("float32")
for c in("k","m"): A[c]=A[c].astype("category")
B=A[["m","dt","k","rs","a60","a120","a200","r5","r20","v5","v60","f60"]];F=A[A.sd.notna()]
B.to_pickle("base.pkl",compression="xz");F.to_pickle("rows.pkl",compression="xz");print("ROWS",len(B),len(F),F.groupby("m",observed=True).size().to_dict())
