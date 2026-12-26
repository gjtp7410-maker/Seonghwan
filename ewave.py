"""
엘리어트 파동: 큰 고점·저점부터 세는 계산 (2026-12 전면 교체)

이전 방식은 최근 꺾임 몇 개만 보고 세어서, 큰 하락 중간의 반등 뒤를 '첫 하락 A파'로 부르는 일이 잦았다.
지금은 이렇게 센다.
  1. 하루 변동폭(ATR14)의 4배 넘게 꺾인 곳을 고점·저점으로 잡고, 지금 진행 중인 구간의 극값도 넣는다.
  2. 기간 안의 가장 높은 고점과 그 앞뒤 최저점부터 보고, 안쪽으로 한 단계씩 좁혀 간다.
  3. 구간 안의 되돌림은 그 구간 전체 크기에 견줘 충분히 클 때만 파동으로 센다(잔물결 제외).
  4. 규칙(2파는 1파 시작점을 지킴, 3파는 가장 짧지 않음, 4파는 1파와 안 겹침)에 어긋나면 그 이름을 쓰지 않는다.
번호: 1~5 상승, 6 = 5개를 넘어 늘어난 상승, 11·12·13 = 하락 A·B·C, 0 = 셀 수 없음
"""
import numpy as np

from indicators import rma, true_range

try:
    from numba import njit
except Exception:  # numba가 없어도 느리게 돌아간다
    def njit(f):
        return f

K = 4.0


@njit
def _zig(h, l, c, thr):
    """날짜마다 그날까지 확정된 꺾임 수(M)와 진행 중 구간(방향 D, 극값 X, 위치 XI). 뒷날 자료는 쓰지 않는다"""
    n = len(c); PI = np.zeros(n + 1, np.int64); PV = np.zeros(n + 1); PT = np.zeros(n + 1, np.int64)
    M = np.zeros(n, np.int64); D = np.zeros(n, np.int64); X = np.zeros(n); XI = np.zeros(n, np.int64)
    m = 0; d = 0; hi = h[0]; lo = l[0]; ih = 0; il = 0
    for i in range(n):
        if h[i] > hi:
            hi = h[i]; ih = i
        if l[i] < lo:
            lo = l[i]; il = i
        if not np.isnan(thr[i]) and i > 0:
            # 직전 고점·저점을 장중에 넘으면 그 순간 방향이 바뀐 것으로 본다
            brk = m > 0 and ((d == 1 and lo < PV[m - 1]) or (d == -1 and hi > PV[m - 1]))
            if (ih < i and d >= 0 and c[i] <= hi - thr[i]) or (d == 1 and brk):
                if d == 0 and il < ih:
                    PI[m] = il; PV[m] = lo; PT[m] = -1; m += 1
                PI[m] = ih; PV[m] = hi; PT[m] = 1; m += 1; d = -1; il = ih if brk else ih + 1; lo = l[il]  # 하루에 양쪽을 다 깬 날은 같은 날을 쓴다
                for j in range(il, i + 1):
                    if l[j] < lo:
                        lo = l[j]; il = j
            elif (il < i and d <= 0 and c[i] >= lo + thr[i]) or (d == -1 and brk):
                if d == 0 and ih < il:
                    PI[m] = ih; PV[m] = hi; PT[m] = 1; m += 1
                PI[m] = il; PV[m] = lo; PT[m] = -1; m += 1; d = 1; ih = il if brk else il + 1; hi = h[ih]
                for j in range(ih, i + 1):
                    if h[j] > hi:
                        hi = h[j]; ih = j
        M[i] = m; D[i] = d; X[i] = hi if d == 1 else lo; XI[i] = ih if d == 1 else il
    return PI[:m], PV[:m], PT[:m], M, D, X, XI


def zig(h, l, c, k=K):
    return _zig(h, l, c, np.maximum(rma(true_range(h, l, c), 14) * k, .01 * c))  # 거의 안 움직이는 종목도 1%는 꺾여야 센다


# ---------- 구간 안의 파동 수 ----------
def _simplify(q, a, b, m):
    """a~b 구간(양 끝이 극값)에서 가장 작은 되돌림부터 지워 되돌림 m개만 남긴다. returns (점 번호 목록, 남은 되돌림 크기들)"""
    s = list(range(a, b + 1)); lg = [abs(q[s[j + 1]][3] - q[s[j]][3]) for j in range(len(s) - 1)]
    while len(s) > 2 * m + 2:
        j = min(range(1, len(lg) - 1), key=lg.__getitem__)  # 안쪽에서 가장 작은 움직임을 앞뒤와 합친다
        lg[j - 1:j + 2] = [abs(q[s[j + 2]][3] - q[s[j - 1]][3])]
        del s[j:j + 2]
    return s, sorted((lg[j] for j in range(1, len(lg), 2)), reverse=True)


def _impulse(p, up, live):
    """꺾임 가격들이 규칙에 맞는 추진 파동인가. 겹침 없음, 3파가 가장 짧지 않음"""
    v = p if up else [-x for x in p]
    if any(v[j + 3] <= v[j] for j in range(1, len(v) - 3, 2)):  # 다음 되돌림의 끝이 앞 파동의 끝과 겹침
        return False
    if len(v) == 6:
        w1, w3, w5 = v[1] - v[0], v[3] - v[2], v[5] - v[4]
        return not (w3 < w1 and w3 < w5)
    return True


def legs(q, a, b):
    """a→b 한 방향 구간을 몇 개 파동으로 셀지. returns 점 번호 목록(길이-1 = 파동 수 1·3·5·7·9)"""
    if b - a < 3:
        return [a, b]
    R = abs(q[b][3] - q[a][3]) or 1e-12; up = q[b][1] > q[a][1]
    s1, r1 = _simplify(q, a, b, 1)
    if r1[0] < .146 * R:
        return [a, b]
    for m in (4, 3, 2):
        if b - a < 2 * m + 1:
            continue
        s, r = _simplify(q, a, b, m)
        if r[-1] >= .1 * R and r[-1] >= (.3 if m == 2 else .5) * r[0] and _impulse([q[j][1] for j in s], up, True):
            return s
    return s1


# ---------- 위에서 아래로 세기 ----------
def _up(q, b, ctx=()):
    """저점 b에서 시작해 b를 깨지 않은 구간"""
    n = len(q) - 1; y = max(range(b + 1, n + 1), key=lambda j: (q[j][1], j)); s = legs(q, b, y); w = len(s) - 1
    if y == n:  # 오르는 중
        if w == 1:
            h = _before(q, b)
            return {"c": 1, "p": list(ctx) if ctx else ([] if h is None else [h]) + [b]}  # ctx: 앞선 하락의 꺾임들(끝이 b)
        return {"c": {3: 3, 5: 5}.get(w, 6), "p": s[:-1]}
    if w == 7:
        return {"c": 6, "p": s}
    z = min(range(y + 1, n + 1), key=lambda j: (q[j][1], -j)); inner = _down(q, y, b)
    ok = q[z][1] > q[b][1] and (w == 1 or (w == 3 and q[z][1] > q[s[1]][1]))
    if not ok:
        inner["over"] = w == 3  # 세 개짜리 상승이 겹쳤다 = 조정 반등이었을 수 있다
        inner["top"] = y
        return inner
    a = 2 if w == 1 else 4
    if inner["c"] == 11:
        return {"c": a, "p": s}
    if inner["c"] in (12, 1):
        return {"c": a + 1, "p": s + [z]}
    inner["up"] = [(a if inner["c"] == 13 else a + 1, s if inner["c"] == 13 else s + [z])] + inner.get("up", [])
    return inner


def _before(q, b):
    return max(range(0, b), key=lambda j: q[j][1]) if b > 0 else None


def _down(q, t, b=None):
    """고점 t에서 시작해 t를 넘지 않은 구간. b: 앞선 상승의 시작 저점"""
    n = len(q) - 1; x = min(range(t + 1, n + 1), key=lambda j: (q[j][1], -j)); s = legs(q, t, x); w = len(s) - 1
    pre = [] if b is None or q[x][1] <= q[b][1] else [b]  # 시작 저점까지 깨졌으면 그 상승은 기준이 아니다
    if x == n:  # 내리는 중
        return {"c": 11 if w == 1 else 13, "p": pre + s[:-1]}
    y = max(range(x + 1, n + 1), key=lambda j: (q[j][1], j))
    if w == 1:
        if y == n:
            return {"c": 12, "p": pre + [t, x]}
        return {"c": 13, "p": pre + [t, x, y]}
    r = _up(q, x, s)
    if r.pop("over", False) and (q[y][1] - q[x][1]) < .786 * (q[t][1] - q[x][1]):  # 겹치는 세 개짜리 반등 뒤 다시 하락 = 더 큰 하락의 C파
        return {"c": 13, "p": pre + [t, x, y]}
    return r


def count(q):
    """q: [(위치, 가격, 종류 1/-1, 로그가격)] 마지막은 진행 중 구간의 극값. returns {c, p(점 번호), up(더 큰 파동들)} 또는 None"""
    n = len(q) - 1
    if n < 1:
        return None
    t = max((j for j in range(n + 1) if q[j][2] == 1), key=lambda j: (q[j][1], j))
    lows = [j for j in range(t) if q[j][2] == -1]; b = min(lows, key=lambda j: (q[j][1], -j)) if lows else None
    if t == n:
        return None if b is None else {**_up(q, b), "big": t}
    x = min(range(t + 1, n + 1), key=lambda j: (q[j][1], -j))
    r = _up(q, b) if b is not None and q[x][1] > q[b][1] else _down(q, t, b)
    r.pop("over", None); r.pop("top", None); r["big"] = t
    return r


def targets(q, r, ex):
    """목표 둘과 무효선. ex: 지금 파동이 이미 찍은 극값"""
    c, P = r["c"], [q[j][1] for j in r["p"]]; T1 = T2 = IV = np.nan; n = len(P)
    if c == 1:
        IV = P[-1]
        if n > 1:
            T1, T2 = (IV + f * (P[-2] - IV) for f in (.382, .618))
    elif c == 2:
        A = P[-1] - P[-2]; T1, T2, IV = ex + A, ex + 1.618 * A, P[-2]
    elif c == 3:
        A = P[1] - P[0]; IV = P[2]; T1, T2 = IV + A, IV + 1.618 * A
    elif c in (4, 5):
        lo = ex if c == 4 else P[4]; x, y = lo + P[1] - P[0], lo + .618 * (P[3] - P[0]); T1, T2 = min(x, y), max(x, y); IV = P[1] if c == 4 else lo
    elif c == 6:
        IV = min(P[-2:])  # 마지막 눌림의 저점
    elif c == 11:
        IV = P[-1]
        if n > 1:
            T1, T2 = (IV - f * (IV - P[-2]) for f in (.382, .618))
    elif c == 12:
        A = P[-2] - P[-1]; IV = P[-1]; T1, T2 = IV + .5 * A, IV + .618 * A
    elif c == 13:
        k = max(range(n), key=lambda j: P[j]); A = P[k] - P[k + 1]; IV = P[-1]; T1, T2 = IV - A, IV - 1.618 * A
    return tuple(float(v) if np.isfinite(v) and v > 0 else np.nan for v in (T1, T2, IV))


def at(Z, i, start=0):
    """i번째 날까지의 자료만으로 센 결과. Z: zig() 결과, start: 그 앞 꺾임은 보지 않는다"""
    PI, PV, PT, M, D, X, XI = Z; m = int(M[i])
    if m < 2 or D[i] == 0:
        return None
    q = [(int(PI[j]), float(PV[j]), int(PT[j]), float(np.log(PV[j]))) for j in range(m) if PI[j] >= start]
    if not q:
        return None
    q.append((int(XI[i]), float(X[i]), int(D[i]), float(np.log(X[i]))))
    r = count(q)
    if r is None:
        return None
    last = r["p"][-1]; tail = q[last + 1:]; dn = r["c"] in (2, 4, 11, 13) or (r["c"] == 6 and q[last][2] == 1)
    e = (min if dn else max)(tail, key=lambda z: z[1])
    T = targets(q, r, e[1])
    return {"c": r["c"], "pts": [(q[j][0], q[j][1]) for j in r["p"]], "ex": (e[0], e[1]), "T1": T[0], "T2": T[1], "IV": T[2],
            "up": [(a, [(q[j][0], q[j][1]) for j in s]) for a, s in r.get("up", [])],
            "big": None if r["big"] in r["p"] or r["big"] >= r["p"][0] else (q[r["big"]][0], q[r["big"]][1])}


def check(r, h, l, i):
    """규칙 검사: 센 결과가 실제 가격과 어긋나면 이유를 돌려준다(없으면 빈 목록)"""
    e = []; c, P = r["c"], r["pts"]; v = [p for _, p in P]; k = [j for j, _ in P]; n = len(P); H = lambda a, b=i: h[min(a, b):b + 1].max(); L = lambda a, b=i: l[min(a, b):b + 1].min(); f = min(k[-1] + 1, r["ex"][0])
    if any(b < a for a, b in zip(k, k[1:])):
        e.append("순서")
    if any((y > x) == (z > y) for x, y, z in zip(v, v[1:], v[2:])):
        e.append("꺾임")
    dn = c in (2, 4, 11, 13)
    if c in (1, 3, 5, 12) and L(k[-1]) < v[-1]:
        e.append("저점깨짐")
    if dn and H(k[-1]) > v[-1]:
        e.append("고점넘음")
    if c in (2, 3, 4, 5, 6) and L(k[0]) < v[0]:
        e.append("시작깨짐")
    if c in (2, 4, 11, 13) and abs(L(f) - r["ex"][1]) > 1e-9 * v[-1]:
        e.append("저점다름")
    if c in (1, 3, 5, 12) and abs(H(f) - r["ex"][1]) > 1e-9 * v[-1]:
        e.append("고점다름")
    if c == 3 and v[2] <= v[0] or c in (4, 5) and (n != (4 if c == 4 else 5) or min(v[4] if c == 5 else r["ex"][1], v[2]) <= (v[1] if 0 else v[0])):
        e.append("2·4파")
    if c == 4 and r["ex"][1] <= v[1] or c == 5 and v[4] <= v[1]:
        e.append("겹침")
    if c == 5 and v[3] - v[2] < v[1] - v[0] and v[3] - v[2] < r["ex"][1] - v[4]:
        e.append("3파짧음")
    if c in (11, 12, 13):
        t = max(range(n), key=lambda j: v[j])
        if H(k[t]) > v[t]:
            e.append("꼭대기아님")
        if t > 1 or (t == 1 and r["ex"][1] <= v[0]):
            e.append("시작점")
        if c == 13 and k[-1] - 1 > k[t] and L(k[t] + 1, k[-1] - 1) < min(v[t + 1:-1]):
            e.append("A저점")
        if c == 11 and t != n - 1 or c == 12 and t != n - 2 or c == 13 and (n - t) % 2 == 0:
            e.append("개수")
    if r["IV"] != r["IV"] or (dn and c > 10 and r["IV"] != v[-1]):
        e.append("무효선")
    return e


def read(h, l, Z, i):
    """at() 결과. 규칙 검사에 걸리면 번호를 0(셀 수 없음)으로 돌리고 마지막 꺾임들만 남긴다"""
    r = at(Z, i)
    if r is None:
        return None
    r["bad"] = check(r, h, l, i)
    if r["bad"]:
        PI, PV = Z[0], Z[1]; m = int(Z[3][i])
        r.update(c=0, T1=np.nan, T2=np.nan, IV=np.nan, up=[], big=None, pts=[(int(PI[j]), float(PV[j])) for j in range(max(m - 5, 0), m)])
    return r


def fields(d):
    """화면에 넘길 값과 날짜별 조회 함수. d: high·low·close 일봉"""
    h, l, c = (d[x].to_numpy(float) for x in ("high", "low", "close")); Z = zig(h, l, c)
    num = lambda v: float(f"{v:.6g}"); pt = lambda z: f"{d.index[z[0]]:%y%m%d}:{num(z[1]):g}" if z[1] < 1e6 and num(z[1]) >= 1e-4 else f"{d.index[z[0]]:%y%m%d}:{num(z[1])}"
    r = read(h, l, Z, len(c) - 1); out = {}
    if r:
        out = {"파동": r["c"], "파동점": ",".join(map(pt, r["pts"]))}
        for k, v in (("파동목표1", r["T1"]), ("파동목표2", r["T2"]), ("파동무효", r["IV"])):
            if v == v:
                out[k] = num(v)
        if r["c"]:
            out["파동극값"] = pt(r["ex"])  # 지금 파동이 이미 찍은 저점(하락) 또는 고점(상승)
            if r["up"]:
                a, s = r["up"][-1]; out["큰파동"] = a; out["큰파동점"] = ",".join(map(pt, s))
            if r["big"]:
                out["파동정점"] = pt(r["big"])  # 지금 파동보다 앞에 있는 기간 안 최고점
    return out, lambda i: read(h, l, Z, i)
