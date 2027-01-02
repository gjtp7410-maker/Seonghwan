import pandas as pd, numpy as np, glob, os, subprocess
subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/FinanceData/marcap", "mc"], check=True)
F = sorted(glob.glob("mc/data/*")); print([os.path.basename(f) for f in F][-14:]); print(subprocess.run("cd mc && git log -1 --format='%cd %s' && head -40 README.md", shell=True, capture_output=True, text=True).stdout[:1800])
O = []
for y in range(2016, 2028):
    f = [x for x in F if str(y) in os.path.basename(x)]
    if not f: continue
    f = f[0]; d = pd.read_parquet(f) if f.endswith("parquet") else pd.read_csv(f, dtype={"Code": str}); d = d.reset_index() if "Date" not in d else d
    if y == 2016: print(list(d.columns)); print(d[d.Code == "005930"].tail(2).to_string())
    d = d[d.Market.isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"])]; c = [x for x in d.columns if x.lower().startswith("cha") and "atio" in x.lower()][0]
    O.append(pd.DataFrame({"d": pd.to_datetime(d.Date).dt.strftime("%Y%m%d").astype(np.int32), "k": d.Code.astype(str), "o": d.Open, "h": d.High, "l": d.Low, "c": d.Close, "r": d[c], "a": d.Amount, "m": d.Marcap, "s": d.Stocks, "q": d.Market.str[:6], "n": d.Name}))
    print(y, d.shape, d.Code.nunique(), O[-1].d.max())
X = pd.concat(O).sort_values(["k", "d"]); K, i = np.unique(X.k.to_numpy(str), return_inverse=True); nm = X.groupby("k").n.last()
np.savez_compressed("cap.npz", K=K, N=nm.loc[K].to_numpy(str), Q=X.groupby("k").q.last().loc[K].to_numpy(str), i=i.astype(np.int16), d=X.d.to_numpy(), **{c: X[c].to_numpy(np.float32) for c in "ohlcrams"})
print(len(X), len(K), os.path.getsize("cap.npz") / 1e6); subprocess.run("split -b 45m cap.npz cap_", shell=True)
