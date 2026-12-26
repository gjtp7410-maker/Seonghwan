"""새 파동 계산(ewave.py) 전 종목 시험: ① 규칙 위반 수 ② 무효선 전에 각 단계까지 간 비율 ③ 날짜를 섞은 가격과 비교"""
import collections, json, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
warnings.filterwarnings("ignore")
import ewave as W

LV = {1: [.382, .5, .618, 1], 2: [.382, .5, .618, .786, 1], 3: [.382, .618, 1, 1.618, 2.618], 4: [.236, .382, .5, .618, 1], 5: [.382, .618, 1, 1.618, 2.618],
      11: [.382, .5, .618, .786, 1], 12: [.382, .5, .618, .786, 1], 13: [.382, .618, 1, 1.618, 2.618]}


def one(a):
    s, h, l, c, shuf = a
    if shuf:  # 하루하루의 움직임은 그대로 두고 순서만 섞는다
        o = np.r_[c[0], c[:-1]]; g = np.random.default_rng(shuf).permutation(len(c)); hh, ll, cc = np.log(h / o)[g], np.log(l / o)[g], np.log(c / o)[g]
        c = c[0] * np.exp(np.cumsum(cc)); o = np.r_[c[0] / np.exp(cc[0]), c[:-1]]; h, l = o * np.exp(hh), o * np.exp(ll)
    Z = W.zig(h, l, c); n = len(c); seen = set(); out = []; bad = collections.Counter(); N = 0; last = None
    for i in range(120, n, 2):
        r = W.at(Z, i, i - 499)
        if r is None: continue
        N += 1; e = W.check(r, h, l, i); k = r["c"]
        for x in e: bad[f"{k}{x}"] += 1
        if e: bad["any"] += 1; continue
        last = (k, bool(r["up"]))
        key = (k, tuple(p[0] for p in r["pts"]))
        if key in seen or k not in LV: continue
        seen.add(key); v = [p[1] for p in r["pts"]]; m = len(v)
        if k in (2, 4, 11, 13):
            z = v[-1]; up = False
            if k == 2: A = v[1] - v[0]
            elif k == 4: A = v[3] - v[2]
            elif k == 11:
                if m < 2: continue
                A = z - v[-2]
            else:
                t = int(np.argmax(v)); A = v[t] / v[t + 1]
                if m - t != 3: continue
        else:
            z = v[-1]; up = True
            if k == 1:
                if m < 2: continue
                A = v[-2] - z
            elif k in (3, 5): A = v[1] - v[0]
            else: A = v[-2] - z
        j0 = r["pts"][-1][0] + 1; H, L = h[j0:], l[j0:]
        q = np.flatnonzero(L < z) if up else np.flatnonzero(H > z)  # 무효선(2파·4파는 앞 고점을 넘어 조정이 끝난 때)
        done = len(q) > 0; e = q[0] if done else len(H)
        x = (H[:e].max() if up else L[:e].min()) if e else z
        D = np.log(z / x) / np.log(A) if k == 13 else abs(x - z) / A
        stop = None
        if k == 4:  # 1파 고점과 겹치기 전에 3파 고점을 넘었나
            w = np.flatnonzero(L <= v[1]); w = w[0] if len(w) else 10**9; u = q[0] if done else 10**9; stop = None if w == u == 10**9 else (bool(u < w), w)
        hit = [None if T != T else (bool(x >= T) if up else bool(x <= T)) if done or (x >= T if up else x <= T) else None for T in (r["T1"], r["T2"])]
        if k in (2, 4):  # 목표는 조정 뒤 위쪽: 시작 저점(4파는 1파 고점)이 깨지기 전에 닿았나
            s0 = i + 1; HH, LL = h[s0:], l[s0:]; w = np.flatnonzero(LL < r["IV"]); w = w[0] if len(w) else 10**9; hit = []
            for T in (r["T1"], r["T2"]):
                u = np.flatnonzero(HH >= T); u = u[0] if len(u) else 10**9; hit.append(None if w == u == 10**9 else bool(u < w))
        out.append((k, float(D), done, hit, None if stop is None else stop[0]))
    return out, N, dict(bad), last


def table(E):
    R = {}
    for k, V in LV.items():
        e = [x for x in E if x[0] == k]
        if not e: continue
        r = {"n": len(e), "s": {}, "hit": []}
        for a in V:
            t = [x[1] >= a for x in e if x[1] >= a or x[2]]
            r["s"][a] = round(100 * float(np.mean(t)), 1) if len(t) >= 100 else None
        for j in (0, 1):
            t = [x[3][j] for x in e if x[3][j] is not None]; r["hit"].append(round(100 * float(np.mean(t))) if len(t) >= 100 else None)
        if k == 4:
            r["g"] = {}
            for a in V[:-1]:
                t = [x[4] for x in e if x[1] >= a and x[4] is not None]; r["g"][a] = round(100 * float(np.mean(t)), 1) if len(t) >= 60 else None
        R[k] = r
    return R


KEY = {'kr': ['005930', '000660', '003350', '035720', '053800', '226490', '069500', '229200', '018260', '329180', '035420', '005380', '373220', '207940', '068270'],
       'us': ['NVDA', 'AAPL', 'MSFT', 'TSLA', 'GOOGL', 'AMZN', 'META', 'AMD', 'PLTR', 'PG'], 'crypto': ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT', 'LINKUSDT', 'DOGEUSDT', 'ADAUSDT', 'BNBUSDT', 'VVVUSDT']}


def main(m):
    import lab
    H = lab.load(m); J = [(s, *(d[k].to_numpy(float) for k in ("high", "low", "close"))) for s, d in H.items()]
    print("종목", len(J), flush=True)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for name, sh in (("REAL", 0), ("SHUF", 1)):
            R = list(ex.map(one, [(*a, sh and i + 1) for i, a in enumerate(J)], chunksize=20)); B = collections.Counter()
            for x in R: B.update(x[2])
            print(name, m, "검사", sum(x[1] for x in R), "위반", dict(B), flush=True)
            if not sh:
                import pandas as pd
                for t in KEY[m]:
                    if t in H: print('KEY', t, round(float(H[t]['close'].iloc[-1]), 4), json.dumps(W.fields(H[t].iloc[-500:])[0], ensure_ascii=False), flush=True)
                bad = [t for t in H if (lambda r: r and r.get('bad'))(W.read(*(H[t].iloc[-500:][k].to_numpy(float) for k in ('high', 'low')), W.zig(*(H[t].iloc[-500:][k].to_numpy(float) for k in ('high', 'low', 'close'))), min(500, len(H[t])) - 1))]
                print('BADNOW', m, len(bad), bad[:20], flush=True)
                print("LAST", m, dict(collections.Counter(str(x[3]) for x in R)), flush=True)
                for z in (0, 1): print("HALF", z, m, json.dumps(table([y for i, x in enumerate(R) if i % 2 == z for y in x[0]])), flush=True)
            print("RESULT", name, m, json.dumps(table([y for x in R for y in x[0]])), flush=True)


if __name__ == "__main__": main(sys.argv[1])
