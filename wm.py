"""긴 일봉을 받아 주봉·월봉으로 묶기(시험용)"""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from collector import fchart
K = json.load(open("codes1976.json"))
def f(k):
    for _ in range(3):
        try:
            d = fchart(k, "day", 5000)
            x = d[["open", "high", "low", "close", "volume"]].set_index(pd.to_datetime(d["date"].astype(int).astype(str)))
            r = {}
            for tf, p in (("week", "W"), ("month", "M")):
                g = x.assign(dd=x.index).groupby(x.index.to_period(p)).agg(dict(open="first", high="max", low="min", close="last", volume="sum", dd="last"))
                r[tf] = np.column_stack([g["dd"].dt.strftime("%Y%m%d").astype(int), g[["open", "high", "low", "close", "volume"]].to_numpy(float)])
            return r
        except Exception as e:
            err = e
    return {tf: np.zeros((0, 6)) for tf in ("week", "month")}
with ThreadPoolExecutor(8) as p:
    R = list(p.map(f, K))
o = {}
for tf in ("week", "month"):
    v = np.vstack([x[tf] for x in R]); n = np.array([len(x[tf]) for x in R], np.int32)
    o[tf + "_n"] = n; o[tf + "_d"] = v[:, 0].astype(np.int32); o[tf] = v[:, 1:].astype(np.float32)
    print(tf, (n == 0).sum(), np.percentile(n, [5, 25, 50, 75, 95]), v[:, 0].min())
np.savez_compressed("wm.npz", **o)
