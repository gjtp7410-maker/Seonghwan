import glob,pandas as pd
P=pd.concat([pd.read_pickle(f) for f in glob.glob("g/*/panel.pkl")],ignore_index=True);P["k"]=P.k.astype("category");P.to_pickle("rows.pkl",compression="xz");print("ROWS",len(P),P.k.nunique(),P.dt.nunique())
