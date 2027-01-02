import pandas as pd, numpy as np, glob, os, subprocess
subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/FinanceData/marcap", "mc"], check=True)
F = sorted(glob.glob("mc/data/*")); O = []; NM = {}
for y in range(2005, 2017):
    f = [x for x in F if str(y) in os.path.basename(x)]
    if not f: print(y, "없음"); continue
    f = f[0]; d = pd.read_parquet(f) if f.endswith("parquet") else pd.read_csv(f, dtype={"Code": str}); d = d.reset_index() if "Date" not in d else d
    if y == 2005: print(d.columns.tolist(), d.Market.unique()[:9])
    d = d[d.Market.astype(str).str.upper().str.startswith(("KOSPI", "KOSDAQ", "STK", "KSQ"))]; c = [x for x in d.columns if x.lower().startswith("cha") and "atio" in x.lower()][0]
    NM.update({str(a): (str(b), str(m)) for a, b, m in zip(d.Code, d.Name, d.Market)})
    O.append(pd.DataFrame({"d": pd.to_datetime(d.Date).dt.strftime("%Y%m%d").astype(np.int32), "k": d.Code.astype(str), "o": d.Open, "h": d.High, "l": d.Low, "c": d.Close, "r": d[c], "a": d.Amount / 1e6, "m": d.Marcap / 1e8}))
    print(y, d.shape, flush=True)
X = pd.concat(O).sort_values(["k", "d"]); K, ki = np.unique(X.k.to_numpy(str), return_inverse=True)
np.savez_compressed("cap_y.npz", K=K, N=np.array([NM[k][0] for k in K]), Q=np.array([NM[k][1] for k in K]), k=ki.astype(np.int16), d=X.d.to_numpy(), **{c: X[c].to_numpy(np.float32) for c in "ohlcram"}); print(len(X), len(K))
subprocess.run("split -b 45m cap_y.npz cap_y_ && rm cap_y.npz && ls -la cap_*", shell=True)
