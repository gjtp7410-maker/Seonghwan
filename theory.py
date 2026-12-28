"""
유명한 차트 이론을 규칙으로 바꿔 종목마다 계산한다. 카드(collector.py)와 과거 시험이 같은 코드를 쓴다.
와인스타인 단계만 매수·매도 점수(score.py)와 TOP 5에 들어가고, 나머지는 참고 정보다. 이름마다 정해진 규칙:
  캔들     최근 3봉의 봉 모양. 앞선 5봉의 방향까지 맞아야 센다
  패턴     큰 꺾임(하루 변동폭의 4배)으로 찾은 이중바닥·이중천장·헤드앤숄더·컵앤핸들·삼각 수렴
  매물대   최근 1년 거래량을 가격대 24칸으로 나눔
  피보     최근 1년 최고가와 그 앞 최저가 사이에서 얼마나 되돌렸는지
  다우     마지막 두 고점과 두 저점의 높낮이
  단계     와인스타인: 30주(150일, 코인 210일)선의 위아래와 기울기
  와이코프 최근 60봉이 옆걸음인지, 오른 날과 내린 날의 거래량 차이 (추정)
  하모닉   마지막 다섯 꺾임의 피보나치 비율 (추정)
  갠       최근 1년 최고가와 최저가의 한가운데
"""
import numpy as np
import pandas as pd

import ewave
from indicators import rma, true_range

CANDLE = {1: "상승 장악형", 2: "망치형", 3: "샛별형", 4: "적삼병", 5: "관통형", -1: "하락 장악형", -2: "유성형", -3: "저녁별형", -4: "흑삼병", -5: "먹구름형"}
PATTERN = {1: "이중바닥", 2: "역헤드앤숄더", 3: "컵앤핸들", 4: "삼각 수렴", -1: "이중천장", -2: "헤드앤숄더"}
HARM = {1: "가틀리", 2: "배트", 3: "나비", 4: "크랩"}


def candle(o, h, l, c, a):
    """returns (번호, 몇 봉 전). 가장 최근 것"""
    n = len(c)
    if n < 12:
        return 0, 0
    body, rng = np.abs(c - o), np.maximum(h - l, 1e-12)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    for k in range(3):
        i = n - 1 - k
        if rng[i] <= 0 or not a[i] > 0:
            continue
        t1, t3 = c[i - 1] - c[i - 6], c[i - 3] - c[i - 8]  # 모양 앞의 방향
        big = lambda j: body[j] >= .6 * a[i]
        up, dn = c[i] > o[i], c[i] < o[i]
        lo, hi = bot[i] - l[i], h[i] - top[i]
        s = lambda j: c[j] > o[j]
        if t3 < 0 and not s(i - 2) and big(i - 2) and body[i - 1] < .35 * body[i - 2] and up and c[i] > (o[i - 2] + c[i - 2]) / 2 and top[i - 1] < (o[i - 2] + c[i - 2]) / 2:
            return 3, k
        if t3 > 0 and s(i - 2) and big(i - 2) and body[i - 1] < .35 * body[i - 2] and dn and c[i] < (o[i - 2] + c[i - 2]) / 2 and bot[i - 1] > (o[i - 2] + c[i - 2]) / 2:
            return -3, k
        if t1 < 0 and up and big(i) and not s(i - 1) and body[i - 1] > 0 and c[i] >= o[i - 1] and o[i] <= c[i - 1]:
            return 1, k
        if t1 > 0 and dn and big(i) and s(i - 1) and body[i - 1] > 0 and c[i] <= o[i - 1] and o[i] >= c[i - 1]:
            return -1, k
        if t3 < 0 and all(s(j) and body[j] >= .5 * a[i] for j in (i - 2, i - 1, i)) and c[i] > c[i - 1] > c[i - 2]:
            return 4, k
        if t3 > 0 and all(c[j] < o[j] and body[j] >= .5 * a[i] for j in (i - 2, i - 1, i)) and c[i] < c[i - 1] < c[i - 2]:
            return -4, k
        if t1 < 0 and up and big(i) and not s(i - 1) and big(i - 1) and o[i] < c[i - 1] and (o[i - 1] + c[i - 1]) / 2 < c[i] < o[i - 1]:
            return 5, k
        if t1 > 0 and dn and big(i) and s(i - 1) and big(i - 1) and o[i] > c[i - 1] and o[i - 1] < c[i] < (o[i - 1] + c[i - 1]) / 2:
            return -5, k
        if rng[i] >= .8 * a[i] and body[i] <= .35 * rng[i]:
            if t1 < 0 and lo >= 2 * max(body[i], .05 * rng[i]) and hi <= .15 * rng[i]:
                return 2, k
            if t1 > 0 and hi >= 2 * max(body[i], .05 * rng[i]) and lo <= .15 * rng[i]:
                return -2, k
    return 0, 0


def pattern(q, c, n):
    """q: 꺾임 [(위치, 가격, 1/-1)], 마지막은 진행 중인 극값. returns (번호, 1=확정 0=만드는 중, 기준선)"""
    out = []
    near = lambda a, b, t: abs(a / b - 1) <= t
    for m in (len(q), len(q) - 1):  # 마지막 꺾임이 하나 더 나온 뒤까지 본다
        p = q[max(m - 5, 0):m]
        if len(p) < 3 or n - p[-1][0] > 40:
            continue
        P, I, last = [x[1] for x in p], [x[0] for x in p], p[-1][2]
        if len(p) == 5 and last == 1 and P[2] > P[0] * 1.03 and P[2] > P[4] * 1.03 and near(P[0], P[4], .08) and near(P[1], P[3], .08):
            nk = P[1] + (P[3] - P[1]) / max(I[3] - I[1], 1) * (n - 1 - I[1])
            if c < P[4]: out.append((-2, int(c < nk), nk))
        if len(p) == 5 and last == -1 and P[2] < P[0] * .97 and P[2] < P[4] * .97 and near(P[0], P[4], .08) and near(P[1], P[3], .08):
            nk = P[1] + (P[3] - P[1]) / max(I[3] - I[1], 1) * (n - 1 - I[1])
            if c > P[4]: out.append((2, int(c > nk), nk))
        x, y, z = P[-3:]
        if last == -1 and len(p) >= 4 and near(x, z, .03) and y > max(x, z) * 1.08 and P[-4] > y and I[-1] - I[-3] >= 10 and c > z:
            out.append((1, int(c > y), y))
        if last == 1 and len(p) >= 4 and near(x, z, .03) and y < min(x, z) * .92 and P[-4] < y and I[-1] - I[-3] >= 10 and c < z:
            out.append((-1, int(c < y), y))
        if len(p) >= 4 and last == -1:
            A, B, C, D = P[-4:]
            if near(A, C, .06) and .12 <= 1 - B / A <= .5 and I[-2] - I[-4] >= 35 and D > A - (A - B) * .5 and c > D:
                out.append((3, int(c > max(A, C)), max(A, C)))
        if len(p) >= 4:
            H = [x[1] for x in p[-4:] if x[2] == 1]; L = [x[1] for x in p[-4:] if x[2] == -1]
            if H[1] < H[0] * .98 and L[1] > L[0] * 1.02 and L[1] < c < H[1]:
                out.append((4, 0, H[1]))
    if not out:
        return 0, 0, np.nan
    return max(out, key=lambda x: (x[1], abs(x[0]) in (2, 3), abs(x[0]) != 4))


def profile(h, l, c, v, bins=24):
    """returns (지금 가격 위에서 거래된 비율, 위쪽 큰 매물대 가격, 아래쪽 큰 매물대 가격)"""
    lo, hi, p = l.min(), h.max(), c[-1]
    if not hi > lo or not v.sum() > 0:
        return np.nan, np.nan, np.nan
    e = np.linspace(lo, hi, bins + 1); w = np.maximum(h - l, (hi - lo) / bins / 10)
    a = np.clip(np.minimum(h[:, None], e[1:]) - np.maximum(l[:, None], e[:-1]), 0, None) / w[:, None]
    s = a.sum(1, keepdims=True); a = np.where(s > 0, a / np.maximum(s, 1e-12), 0)
    b = (a * v[:, None]).sum(0); mid = (e[1:] + e[:-1]) / 2; t = b.sum()
    j = min(int((p - lo) / (hi - lo) * bins), bins - 1); f = (e[j + 1] - p) / (e[j + 1] - e[j])
    up = (b[j + 1:].sum() + b[j] * f) / t
    big = b >= 1.3 * t / bins
    U = [k for k in range(j + 1, bins) if big[k]]; D = [k for k in range(j) if big[k]]
    return up, mid[max(U, key=lambda k: b[k])] if U else np.nan, mid[max(D, key=lambda k: b[k])] if D else np.nan


def wyckoff(h, l, c, v, a):
    """returns (번호, 구간 위, 구간 아래, 오른 날/내린 날 거래량). 1 매집 2 상승 3 분산 4 하락 5 스프링 6 업스러스트 0 뚜렷하지 않음"""
    n = len(c)
    if n < 130:
        return 0, np.nan, np.nan, np.nan
    q = np.diff(c, prepend=c[0])[-60:]; V = v[-60:]
    u, d = V[q > 0].sum(), V[q < 0].sum(); r = u / d if d > 0 else np.nan
    H, L = h[-60:-10].max(), l[-60:-10].min(); A = a[-1]; flat = H - L <= 9 * A and abs(c[-10:].mean() - c[-60:-50].mean()) <= 3 * A
    pre = c[-61] / c[-min(n, 181)] - 1
    if flat and L - 1.5 * A <= l[-10:].min() < L and c[-1] > L:
        return 5, H, L, r
    if flat and H < h[-10:].max() <= H + 1.5 * A and c[-1] < H:
        return 6, H, L, r
    if flat and L <= c[-1] <= H and r == r:
        if r >= 1.2: return 1, H, L, r
        if r <= .83: return 3, H, L, r
        return 0, H, L, r
    m = c[-60:].mean()
    return (2 if c[-1] > m and c[-1] > c[-61] else 4 if c[-1] < m and c[-1] < c[-61] else 0), np.nan, np.nan, r


def harmonic(q, n):
    """returns (번호, 1=상승 반전 -1=하락 반전, 반전 자리)"""
    if len(q) < 5 or n - q[-1][0] > 15:
        return 0, 0, np.nan
    X, A, B, C, D = (x[1] for x in q[-5:]); s = -q[-1][2]; xa, ab, bc = abs(A - X), abs(B - A), abs(C - B)
    if min(xa, ab, bc) <= 0:
        return 0, 0, np.nan
    b, k, d = ab / xa, bc / ab, abs(A - D) / xa
    if not .34 <= k <= .93:
        return 0, 0, np.nan
    for code, (b0, b1, dd) in ((1, (.56, .68, .786)), (2, (.35, .55, .886)), (3, (.73, .84, 1.27)), (4, (.35, .65, 1.618))):
        if b0 <= b <= b1 and abs(d - dd) <= .05 * max(1, dd):
            return code, s, D
    return 0, 0, np.nan


def stage(c, year=252):
    """와인스타인 단계. returns (1 바닥 2 상승 3 천장 4 하락, 30주선과의 거리, 30주선) 또는 None. 매수·매도 점수도 이 값을 쓴다"""
    k = 210 if year == 365 else 150  # 코인은 쉬는 날이 없어 30주 = 210일
    if len(c) < k + 100:
        return None
    m = lambda j: c[len(c) - j - k:len(c) - j].mean()
    p, w, w4, w20 = c[-1], m(0), m(20), m(100); sl = w / w4 - 1
    return (2 if p > w and sl > .01 else 4 if p < w and sl < -.01 else 1 if w20 > w else 3), p / w - 1, w


def calc(o, h, l, c, v, year=252):
    """마지막 봉까지의 자료로 이론별 값과 판정(1 좋음 / 0 보통 / -1 나쁨 / None 해당 없음)"""
    n = len(c); R = {}; J = {}
    if n < 60:
        return R, J
    p = c[-1]; a = rma(true_range(h, l, c), 14); a = np.where(np.isnan(a), np.nan, a)
    H, L, C, V = h[-year:], l[-year:], c[-year:], np.nan_to_num(v[-year:])
    if o is not None:
        k, g = candle(o, h, l, c, a); R["캔들"] = (k, g); J["캔들"] = int(np.sign(k)) if k else None
    Z = ewave.zig(h, l, c); PI, PV, PT, M, D, X, XI = Z; m = int(M[-1]); q = [(int(PI[j]), float(PV[j]), int(PT[j])) for j in range(m)]
    if D[-1]:
        q.append((int(XI[-1]), float(X[-1]), int(D[-1])))
    k, s, nk = pattern(q, p, n); R["패턴"] = (k, s, nk); J["패턴"] = (0 if k == 4 or not s else int(np.sign(k))) if k else None
    u, x, y = profile(H, L, C, V); R["매물대"] = (u, x, y); J["매물대"] = None if u != u else 1 if u <= .2 else -1 if u >= .6 else 0
    t = int(np.argmax(H)); b = float(L[:t + 1].min()); r = (H[t] - p) / (H[t] - b) if H[t] > b else np.nan
    if t >= 20 and H[t] / b >= 1.15 and r == r:
        R["피보"] = (r, H[t] - .382 * (H[t] - b), H[t] - .618 * (H[t] - b)); J["피보"] = 1 if .382 <= r <= .618 else -1 if r > .786 else 0
    hi, lo = [x[1] for x in q if x[2] == 1][-2:], [x[1] for x in q if x[2] == -1][-2:]
    if len(hi) == 2 and len(lo) == 2:
        k = 1 if hi[1] > hi[0] and lo[1] > lo[0] else -1 if hi[1] < hi[0] and lo[1] < lo[0] else 0; R["다우"] = (k, hi[1], lo[1]); J["다우"] = k
    st = stage(c, year)
    if st:
        R["단계"] = st; J["단계"] = {2: 1, 1: 0, 3: 0, 4: -1}[st[0]]
    k, x, y, r = wyckoff(h, l, c, np.nan_to_num(v), a); R["와이코프"] = (k, x, y, r); J["와이코프"] = {1: 1, 2: 1, 5: 1, 3: -1, 4: -1, 6: -1, 0: 0}[k]
    k, s, x = harmonic(q, n); R["하모닉"] = (k, s, x); J["하모닉"] = s if k else None
    x = (H.max() + L.min()) / 2; R["갠"] = (x,); J["갠"] = 1 if p > x else -1
    return R, J


KEYS = ("캔들", "패턴", "매물대", "피보", "다우", "단계", "와이코프", "하모닉", "갠")


def fields(d, year=252) -> dict:
    """카드용: 이론 = 'KEYS 순서로 판정:값,값…' 을 | 로 이은 글자, 와인스타인 = 1~4단계"""
    g = lambda k: d[k].to_numpy(float) if k in d else None
    o, h, l, c, v = (g(k) for k in ("open", "high", "low", "close", "volume"))
    ok = np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    o, h, l, c, v = (None if x is None else x[ok] for x in (o, h, l, c, v))
    R, J = calc(o, h, l, c, np.zeros(len(c)) if v is None else v, year)
    if not R:
        return {}
    f = lambda v: "" if v is None or v != v else f"{float(v):.4g}" if abs(v) < 1000 else f"{float(v):.0f}"
    out = {"이론": "|".join(("" if J.get(k) is None else str(J[k])) + ":" + ",".join(map(f, R[k])) if k in R else "" for k in KEYS)}
    if "단계" in R:
        out["와인스타인"] = R["단계"][0]
    return out
