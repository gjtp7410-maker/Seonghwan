"""주봉·월봉 긴 시세 받기(시험용)"""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from collector import fchart
K = json.load(open("codes1976.json"))
def f(a):
    k, tf, n = a
    for _ in range(3):
        try:
            d = fchart(k, tf, n)
            return k, tf, d[["date", "open", "high", "low", "close", "volume"]].to_numpy(float)
        except Exception:
            pass
    return k, tf, np.zeros((0, 6))
with ThreadPoolExecutor(8) as p:
    R = list(p.map(f, [(k, tf, n) for k in K for tf, n in (("week", 760), ("month", 300))]))
o = {}
for tf in ("week", "month"):
    r = [x for x in R if x[1] == tf]
    o[tf + "_n"] = np.array([len(x[2]) for x in r], np.int32)
    v = np.vstack([x[2] for x in r])
    o[tf + "_d"] = v[:, 0].astype(np.int32); o[tf] = v[:, 1:].astype(np.float32)
    print(tf, len(r), (o[tf + "_n"] == 0).sum(), v[:, 0].min(), v[:, 0].max())
np.savez_compressed("wm.npz", **o)
