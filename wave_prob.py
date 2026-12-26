"""파동 단계별로 실제로 돌아선 비율. 파동이 인식된 시점까지의 정보로 구간을 정하고, 그 뒤 확정된 꺾임으로 깊이를 잰다"""
import json, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
import score as S
from indicators import rma, true_range

LV = {1: [.382, .5, .618, 1], 2: [.382, .5, .618, .786, 1], 3: [.618, 1, 1.618, 2.618], 4: [.236, .382, .5, .618, 1], 5: [.618, 1, 1.618, 2.618],
      11: [.382, .5, .618, .786, 1], 12: [.382, .5, .618, .786, 1], 13: [.382, .618, 1, 1.618, 2.618]}


def pivots(h, l, c, thr):
    """score._wave와 같은 꺾임 판정 + 확정된 봉 번호"""
    P, d = [], 0; hi, lo, ih, il = h[0], l[0], 0, 0
    for i in range(1, len(c)):
        if np.isnan(thr[i]):
            hi, lo, ih, il = h[i], l[i], i, i; continue
        if h[i] > hi: hi, ih = h[i], i
        if l[i] < lo: lo, il = l[i], i
        if d >= 0 and c[i] <= hi - thr[i] and ih < i:
            P.append((ih, hi, 1, i)); d = -1; j = ih + 1 + int(np.argmin(l[ih + 1:i + 1])); lo, il = l[j], j
        elif d <= 0 and c[i] >= lo + thr[i] and il < i:
            P.append((il, lo, -1, i)); d = 1; j = il + 1 + int(np.argmax(h[il + 1:i + 1])); hi, ih = h[j], j
    return P


def events(h, l, c):
    """(코드, 깊이, 확정 여부, 확인선 경주 결과, 닿은 순간들) 목록. 깊이는 다음 꺾임 또는 자료 끝까지의 극값"""
    thr = S.rma(S.true_range(h, l, c), 14) * 4
    code, T1, T2, IV, *_ = S._wave(h, l, c, thr); P = pivots(h, l, c, thr); out = []; n = len(c)
    PI = _[1]; assert len(PI) == len(P) and all(a == b[0] for a, b in zip(PI, P)), "꺾임 불일치"
    for m in range(3, len(P) + 1):
        a, b = P[m - 1][3], (P[m][3] if m < len(P) else n); V = [x[1] for x in P[:m]]; seen = set()
        for i in range(a, b):
            k = int(code[i])
            if k in seen or k not in LV: continue
            seen.add(k); f = None
            up = k in (1, 3, 5, 12)
            if P[m - 1][2] != (-1 if up else 1): continue
            v = V[-1]
            if k == 1: A = V[-2] - v
            elif k == 2: A = v - V[-2]
            elif k == 3: A = V[-2] - V[-3]
            elif k == 4: A = v - V[-2]
            elif k == 5: A = V[-4] - V[-5]
            elif k == 11:
                if not np.isfinite(T1[i]): continue
                A = (v - T1[i]) / .382
            elif k == 12: A = V[-2] - v
            else:
                A = V[-3] - V[-2]
                if np.isfinite(T1[i]):
                    if abs(v - T1[i] - A) > 1e-6 * v: continue
                elif m >= 5 and V[-5] >= V[-3]: continue
            if not A > 0: continue
            end = P[m][1] if m < len(P) else None
            x = end if end is not None else (h[P[m - 1][0] + 1:].max() if up else l[P[m - 1][0] + 1:].min())
            if k == 13: D = np.log(v / x) / np.log(V[-3] / V[-2])
            else: D = ((x - v) if up else (v - x)) / A
            race = None
            if k in (2, 4):  # 단계에 닿은 뒤 확인선(직전 고점)과 무효선(2파=시작 저점, 4파=1파 고점) 중 무엇이 먼저인가
                stop = V[-2] if k == 2 else V[-3]; race = {}; s0 = P[m - 1][0] + 1; H, L = h[s0:], l[s0:]
                for q in LV[k][:-1]:
                    t = np.flatnonzero(L <= v - q * A)
                    if not len(t): break
                    hh, ll = H[t[0] + 1:], L[t[0]:]
                    u = np.flatnonzero(hh > v); w = np.flatnonzero(ll < stop); u = u[0] + 1 if len(u) else 10**9; w = w[0] if len(w) else 10**9
                    race[q] = None if u == w == 10**9 else int(u < w)
            out.append((k, float(D), end is not None, race))
    return out


def table(E):
    R = {}
    for k, L in LV.items():
        e = [x for x in E if x[0] == k]; r = {"n": len(e), "lv": {}}
        for a, b in zip(L, L[1:] + [np.inf]):
            t = [x for x in e if x[1] >= a and (x[2] or x[1] >= b)]  # 이 단계에 닿았고 결과를 아는 것
            if len(t) < 30: continue
            g = [x[3][a] for x in t if x[3] and x[3].get(a) is not None]
            r["lv"][a] = [len(t), round(100 * np.mean([x[1] < b for x in t]), 1), round(100 * np.mean(g), 1) if len(g) >= 30 else None]
        R[k] = r
    return R


def main(m):
    import lab
    lab.AGG = lab.B.AGG
    H = lab.load(m); E = []; ev = []; bad = 0
    for s, d in H.items():
        try: x = events(*(d[k].to_numpy(float) for k in ("high", "low", "close")))
        except Exception as e:
            bad += 1; print("실패", s, repr(e)[:80]) if bad < 5 else None; continue
        E += x; ev.append(x)
    print("종목", len(H), "실패", bad, "구간", len(E), flush=True)
    print("RESULT", m, json.dumps(table(E), ensure_ascii=False), flush=True)
    for z in (0, 1): print("HALF", z, m, json.dumps(table([y for i, x in enumerate(ev) if i % 2 == z for y in x])), flush=True)


if __name__ == "__main__": main(sys.argv[1])
