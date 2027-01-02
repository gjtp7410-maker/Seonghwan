import pandas as pd, numpy as np, glob, os, subprocess
subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/FinanceData/marcap", "mc"], check=True)
F = sorted(glob.glob("mc/data/*")); rd = lambda f: (lambda d: d.reset_index() if "Date" not in d else d)(pd.read_parquet(f) if f.endswith("parquet") else pd.read_csv(f, dtype={"Code": str}))
C = set()
for y in range(2016, 2028):
    f = [x for x in F if str(y) in os.path.basename(x)]
    if f:
        d = rd(f[0]); d = d[d.Market.isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"]) & (d.Marcap >= 4.9e11)]; C |= set(d.Code.astype(str))
C = {c for c in C if c[-1] == "0"}; print(len(C), flush=True)
O = []
for y in range(2010, 2028):
    f = [x for x in sorted(glob.glob("mc/data/*")) if str(y) in os.path.basename(x)]
    if not f: continue
    f = f[0]; d = pd.read_parquet(f) if f.endswith("parquet") else pd.read_csv(f, dtype={"Code": str}); d = d.reset_index() if "Date" not in d else d
    d = d[d.Code.astype(str).isin(C)]; c = [x for x in d.columns if x.lower().startswith("cha") and "atio" in x.lower()][0]
    O.append(pd.DataFrame({"d": pd.to_datetime(d.Date).dt.strftime("%Y%m%d").astype(np.int32), "k": d.Code.astype(str), "o": d.Open, "h": d.High, "l": d.Low, "c": d.Close, "r": d[c], "v": d.Volume, "a": d.Amount, "m": d.Marcap, "s": d.Stocks}))
    print(y, d.shape, flush=True)
X = pd.concat(O).sort_values(["k", "d"]); np.savez_compressed("cap_x.npz", k=X.k.to_numpy(str), **{c: X[c].to_numpy(float) for c in "vm"}, **{c: X[c].to_numpy(np.float32) for c in "ohlcr"}, d=X.d.to_numpy()); print(len(X), X.k.nunique())

subprocess.run("split -b 45m cap_x.npz cap_x_ && rm cap_x.npz && ls -la cap_*", shell=True)
