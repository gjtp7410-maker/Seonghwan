"""
매수·매도 점수와 엘리어트 파동. 카드(collector.py)와 과거 시험이 같은 코드를 쓴다.

- ind40(d)   매수 20개·매도 20개 지표의 켜짐/꺼짐 (일봉 전체 기간)
- 점수 재료  지표 묶음 비율, 20일선 이격, 신호 뒤 경과·상승폭, 파동, 목표가까지 남은 폭
- 파동       ewave.py: 큰 고점·저점부터 세는 엘리어트 파동
"""
import numpy as np
import pandas as pd

import ewave
from indicators import _done_state, chandelier, rma, sqzmom, supertrend, true_range

try:
    from numba import njit
except ImportError:  # 카드 수집에서는 없어도 된다
    def njit(f):
        return f

BUY = {"추세": ["슈퍼트렌드", "하프트렌드", "이치모쿠", "헐 이평", "레인지필터", "EMA 정배열", "볼텍스"],
       "SQZMOM": ["SQZMOM 연초록"],
       "힘": ["MACD", "ADX·DMI", "QQE MOD"],
       "과매도": ["빅스 픽스", "웨이브트렌드", "RSI", "볼린저 하단", "스토캐스틱RSI"],
       "거래량": ["OBV", "거래량 급증", "CMF", "돈치안 돌파"]}
SELL = {"이탈": ["샹들리에", "UT Bot", "알파트렌드", "파라볼릭SAR", "돈치안 하단", "슈퍼트렌드", "ATR 추적선", "SSL 채널", "헐 하락"],
        "과열": ["RSI", "웨이브트렌드", "볼린저 상단", "스토캐스틱RSI", "MFI", "CCI"],
        "둔화": ["다이버전스", "SQZMOM 진초록", "MACD 데드", "이치모쿠 기준선", "CMF 하락"]}
BN = [x for g in BUY.values() for x in g]
SN = [x for g in SELL.values() for x in g]


@njit
def _half(h, l, c, hm, lm, hh, ll):
    n = len(c); up = np.ones(n, np.bool_); tr = 0; nx = 0; mx = l[0]; mn = h[0]
    for i in range(2, n):
        if nx == 1:
            mx = max(ll[i], mx)
            if hm[i] < mx and c[i] < l[i - 1]:
                tr = 1; nx = 0; mn = hh[i]
        else:
            mn = min(hh[i], mn)
            if lm[i] > mn and c[i] > h[i - 1]:
                tr = 0; nx = 1; mx = ll[i]
        up[i] = tr == 0
    return up


@njit
def _alpha(h, l, atr, mfi):
    n = len(h); at = np.zeros(n); up = np.zeros(n, np.bool_); s = False
    for i in range(n):
        if np.isnan(atr[i]) or np.isnan(mfi[i]):
            continue
        p = at[i - 1] if i else 0.0
        if mfi[i] >= 50:
            at[i] = max(l[i] - atr[i], p) if p > 0 else l[i] - atr[i]
        else:
            at[i] = min(h[i] + atr[i], p) if p > 0 else h[i] + atr[i]
        if i > 1 and at[i - 2] > 0:
            s = True if at[i] > at[i - 2] else False if at[i] < at[i - 2] else s
        up[i] = s
    return up


@njit
def _range(x, r):
    n = len(x); f = x[0]; up = np.zeros(n, np.bool_); s = False
    for i in range(1, n):
        if np.isnan(r[i]):
            continue
        g = max(f, x[i] - r[i]) if x[i] > f else min(f, x[i] + r[i])
        s = True if g > f else False if g < f else s
        f = g; up[i] = s
    return up


@njit
def _trail(c, a):
    n = len(c); ts = 0.0; up = np.zeros(n, np.bool_); ln = np.full(n, np.nan)
    for i in range(1, n):
        if np.isnan(a[i]):
            continue
        if c[i] > ts and c[i - 1] > ts:
            ts = max(ts, c[i] - a[i])
        elif c[i] < ts and c[i - 1] < ts:
            ts = min(ts, c[i] + a[i])
        else:
            ts = c[i] - a[i] if c[i] > ts else c[i] + a[i]
        up[i] = c[i] > ts; ln[i] = ts
    return up, ln


@njit
def _chand(c, a, hi, lo):
    n = len(c); up = np.nan; dn = np.nan; d = True; o = np.ones(n, np.bool_)
    for i in range(1, n):
        if np.isnan(a[i]) or np.isnan(hi[i]):
            continue
        u = hi[i] - a[i]; w = lo[i] + a[i]
        if not np.isnan(up):
            d = True if c[i] > dn else False if c[i] < up else d
            if c[i - 1] > up:
                u = max(u, up)
            if c[i - 1] < dn:
                w = min(w, dn)
        up = u; dn = w; o[i] = d
    return o


@njit
def _sar(h, l):
    n = len(h); o = np.ones(n, np.bool_); t = True; s = l[0]; e = h[0]; a = .02
    for i in range(1, n):
        s += a * (e - s)
        if t:
            s = min(s, l[i - 1], l[max(i - 2, 0)])
            if l[i] < s:
                t = False; s = e; e = l[i]; a = .02
            elif h[i] > e:
                e = h[i]; a = min(a + .02, .2)
        else:
            s = max(s, h[i - 1], h[max(i - 2, 0)])
            if h[i] > s:
                t = True; s = e; e = h[i]; a = .02
            elif l[i] < e:
                e = l[i]; a = min(a + .02, .2)
        o[i] = t
    return o


@njit
def _qqe(r, dar):
    n = len(r); lb = 0.0; sb = 0.0; t = 1; o = np.full(n, np.nan)
    for i in range(1, n):
        if np.isnan(dar[i]) or np.isnan(r[i - 1]):
            continue
        nl = r[i] - dar[i]; ns = r[i] + dar[i]; pl = lb; ps = sb
        lb = max(pl, nl) if r[i - 1] > pl and r[i] > pl else nl
        sb = min(ps, ns) if r[i - 1] < ps and r[i] < ps else ns
        if r[i] > ps and r[i - 1] <= ps:
            t = 1
        elif r[i] < pl and r[i - 1] >= pl:
            t = -1
        o[i] = lb if t == 1 else sb
    return o


def ind40(d: pd.DataFrame):
    """returns (매수 n×20 bool, 매도 n×20 bool, 20일선 이격, ATR 추적선)"""
    o_, h, l, c, v = (np.asarray(d[k], float) if k in d else None for k in ("open", "high", "low", "close", "volume"))
    v = np.zeros(len(c)) if v is None else np.nan_to_num(v)
    e = lambda x, n: pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()
    R = lambda x, n: pd.Series(x).rolling(n)
    sma, mx, mn, sm = (lambda x, n: R(x, n).mean().to_numpy()), (lambda x, n: R(x, n).max().to_numpy()), (lambda x, n: R(x, n).min().to_numpy()), (lambda x, n: R(x, n).sum().to_numpy())
    p = lambda x, k=1: np.r_[np.full(k, np.nan), x[:-k]]
    with np.errstate(all="ignore"):
        tr, q = true_range(h, l, c), np.diff(c, prepend=c[0])
        rs = lambda n: 100 - 100 / (1 + rma(np.clip(q, 0, None), n) / np.maximum(rma(np.clip(-q, 0, None), n), 1e-12))
        T, _ = supertrend(h, l, c)
        _, col, _, _ = sqzmom(h, l, c)
        r, ap = rs(14), (h + l + c) / 3
        wma = lambda x, n: np.r_[np.full(n - 1, np.nan), np.convolve(x, np.arange(n, 0, -1) / (n * (n + 1) / 2), "valid")] if len(x) >= n else np.full(len(x), np.nan)
        hx = 2 * wma(c, 27) - wma(c, 55)
        hm = np.r_[np.full(54, np.nan), wma(hx[54:], 7)][:len(c)]
        mid = lambda n: (mx(h, n) + mn(l, n)) / 2
        tk, kj = mid(9), mid(26)
        A, Bb = p((tk + kj) / 2, 26), p(mid(52), 26)
        mac = e(c, 12) - e(c, 26); sg = e(mac, 9)
        a14 = rma(tr, 14)
        pdm, mdm = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
        d1, d2 = (rma(np.where((x > y) & (x > 0), x, 0.0), 14) / a14 for x, y in ((pdm, mdm), (mdm, pdm)))
        adx = rma(np.nan_to_num(100 * abs(d1 - d2) / (d1 + d2)), 14)
        es = e(ap, 10); de = e(abs(ap - es), 10)
        wt = e(np.nan_to_num((ap - es) / (.015 * np.maximum(de, 1e-12))), 21)
        m20, s20 = sma(c, 20), R(c, 20).std(ddof=0).to_numpy()
        K = sma((r - mn(r, 14)) / np.maximum(mx(r, 14) - mn(r, 14), 1e-9) * 100, 3)
        hc = mx(c, 22); wv = (hc - l) / hc * 100
        vix = (wv >= sma(wv, 20) + 2 * R(wv, 20).std(ddof=0).to_numpy()) | (wv >= mx(wv, 50) * .85)
        f, da = ap * v, np.diff(ap, prepend=ap[0])
        mfi = 100 - 100 / (1 + sm(np.where(da > 0, f, 0), 14) / np.maximum(sm(np.where(da < 0, f, 0), 14), 1e-9))
        cmf = sm(np.where(h > l, ((c - l) - (h - c)) / np.maximum(h - l, 1e-12), 0) * v, 20) / np.maximum(sm(v, 20), 1e-9)
        W = np.lib.stride_tricks.sliding_window_view(ap, 20)
        cci = (ap - sma(ap, 20)) / np.maximum(.015 * np.r_[np.full(19, np.nan), np.abs(W - W.mean(1, keepdims=True)).mean(1)], 1e-12)
        obv = np.cumsum(np.sign(q) * v); vr = v / np.maximum(p(sma(v, 20)), 1e-9)
        vp, vm = sm(abs(h - p(l)), 14), sm(abs(l - p(h)), 14)
        rr = e(e(abs(q), 100), 199) * 3
        m6 = e(np.nan_to_num(rs(6), nan=50), 5)
        tl = _qqe(m6, e(e(abs(np.diff(m6, prepend=m6[0])), 11), 11) * 3) - 50
        up2 = sma(tl, 50) + .35 * R(tl, 50).std(ddof=0).to_numpy()
        ssl = pd.Series(np.where(c > sma(h, 10), 1.0, np.where(c < sma(l, 10), -1.0, np.nan))).ffill().to_numpy()
        div = (mx(c, 5) > p(mx(c, 35), 5)) & (mx(r, 5) < p(mx(r, 35), 5) - 3)
        e20, e50, e200 = e(c, 20), e(c, 50), e(c, 200)
        atr_up, atr_ln = _trail(c, a14 * 3)
        b = [T == 1, _half(h, l, c, sma(h, 2), sma(l, 2), mx(h, 2), mn(l, 2)), (c > np.fmax(A, Bb)) & (tk > kj), hm > p(hm, 2), _range(c, rr),
             (c > e20) & (e20 > e50) & (e50 > e200), vp > vm, col == 2, mac > sg, (adx >= 25) & (d1 > d2), (m6 - 50 > 3) & (m6 - 50 > up2),
             vix, wt < -53, r < 30, c < m20 - 2 * s20, K < 20, obv >= mx(obv, 20), (vr >= 2) & (q > 0), cmf > 0, c > p(mx(h, 20))]
        s = [~_chand(c, rma(tr, 22) * 3, mx(c, 22), mn(c, 22)), ~_trail(c, rma(tr, 10))[0], ~_alpha(h, l, sma(tr, 14), mfi), ~_sar(h, l), c < p(mn(l, 10)), T == -1,
             ~atr_up, ssl == -1, hm < p(hm, 2), r > 70, wt > 53, c > m20 + 2 * s20, K > 80, mfi > 80, cci > 100, div, col == 1, mac < sg, c < kj, cmf < 0]
        return np.column_stack(b), np.column_stack(s), c / m20 - 1, atr_ln


def rsi_htf(d, per, n=14):
    """주봉·월봉 RSI를 '그날 차트에 보이는 값'으로: 마감된 봉까지의 평균에 진행 중인 봉을 한 번 더한다"""
    lab, c = d.index.to_period(per), d["close"].to_numpy(float)
    C = pd.Series(c).groupby(np.asarray(lab.astype("int64"))).last()
    q = np.diff(C.to_numpy(), prepend=C.iloc[0])
    u, w = rma(np.clip(q, 0, None), n), rma(np.clip(-q, 0, None), n)
    k = C.index.get_indexer(np.asarray(lab.astype("int64"))) - 1
    ok = k >= n - 1
    k0 = np.maximum(k, 0)
    x = c - C.to_numpy()[k0]
    U, D = (u[k0] * (n - 1) + np.clip(x, 0, None)) / n, (w[k0] * (n - 1) + np.clip(-x, 0, None)) / n
    return np.where(ok, 100 - 100 / (1 + U / np.maximum(D, 1e-12)), np.nan)


def signal_age(on: np.ndarray, c: np.ndarray):
    """신호가 이어진 봉 수(0 = 오늘 새로)와 신호 첫날 종가 대비 상승률, 첫날 위치. 신호가 없으면 -1 / nan / -1"""
    n = len(on); age = np.full(n, -1); g = np.full(n, np.nan); st = np.full(n, -1); s = 0
    for i in range(n):
        if on[i]:
            if i == 0 or not on[i - 1]:
                s = i
            age[i] = i - s; g[i] = c[i] / c[s] - 1; st[i] = s
    return age, g, st


def _pos(G, k):
    i = 0
    for g, L in G.items():
        if g == k:
            return list(range(i, i + len(L)))
        i += len(L)


TF_W = {"일": 1, "주": 2, "월": 3}  # 긴 봉일수록 점수를 더 준다
MIN_BARS = 30


def last_groups(frame, bars=130):
    """그 봉의 마지막 값 기준 묶음별 켜진 비율. 봉이 부족하면 None"""
    x = {k: np.asarray(frame[k], float)[-bars:] for k in ("open", "high", "low", "close", "volume") if k in frame}
    if len(x["close"]) < MIN_BARS:
        return None
    b, s, _, _ = ind40(x)
    return np.r_[[b[-1, _pos(BUY, k)].mean() for k in BUY], [s[-1, _pos(SELL, k)].mean() for k in SELL]]


GN = ["매수_" + k for k in BUY] + ["매도_" + k for k in SELL]


def blend(D, W, M):
    """일·주·월 묶음 비율을 1:2:3으로 합친다. 없는 봉은 빼고 나눈다"""
    t = [(x, w) for x, w in ((D, 1), (W, 2), (M, 3)) if x is not None]
    return dict(zip(GN, sum(np.asarray(x) * w for x, w in t) / sum(w for _, w in t)))


# 점수 배점 (합 100)
# 과매도 묶음은 추세 신호와 부딪혀 거의 켜지지 않고, 이탈 묶음은 과열이 아니라 이미 떨어지는 종목에서 켜져서 점수에서 뺐다(2026-12-28)
P_SELL = {"과열": 45, "이격": 15, "상승": 12, "둔화": 8, "파동": 10, "목표": 10}
P_BUY = {"신호": 20, "신선": 15, "안과열": 20, "추세": 10, "SQZMOM": 10, "힘": 3, "거래량": 2, "파동": 10, "목표": 10}

# 파동 번호별 비율. 1~5 상승, 6 늘어난 상승, 11·12·13 하락 A·B·C, 0 셀 수 없음
W_BUY = {3: 1, 1: .7, 2: .6, 4: .6, 5: .3, 0: .3, 12: .2, 6: .1, 11: 0, 13: 0}
W_SELL = {3: .2, 1: .2, 2: .4, 4: .4, 0: .5, 5: .7, 12: .7, 13: .8, 6: 1, 11: 1}


def wave_parts(code, t2, risk):
    """
    파동과 목표 차액의 0~1 비율. code: 파동 번호, t2: 2차 목표까지 등락률, risk: 방어선까지 잃을 폭(0.02~0.10)
    returns 매수_파동, 매수_목표, 매도_파동, 매도_목표
      매수_목표  남은 폭(20%면 만점)과 손익비(2배면 만점)를 반씩
      매도_목표  목표에 가까울수록 높고, 목표를 지났으면 1. 하락 A·C파는 아래 목표까지 남은 폭
    """
    has = t2 == t2
    dn = code in (11, 13)
    up = max(t2, 0.0) if has and not dn and code not in (0, 6) else 0.0
    risk = min(max(risk, .02), .1)
    sell = (min(max(-t2 / .2, 0), 1) if has else .5) if dn else .5 if code == 0 else 1.0 if code == 6 else 1 - min(up / .2, 1)
    return W_BUY.get(code, .3), .5 * min(up / .2, 1) + .5 * min(up / risk / 2, 1), W_SELL.get(code, .5), sell


# 원점수 → 0~100 점수표: 과거 10년(코인 5년) 종목·날짜 가운데 몇 % 자리인지. 90점 = 과거의 90%보다 높음
QT = {
    "kr": {"buy": [6.8, 8.0, 8.2, 8.4, 8.7, 8.8, 9.0, 9.2, 9.4, 9.6, 9.8, 10.0, 10.2, 10.3, 10.5, 10.7, 10.9, 11.1, 11.3, 11.5, 11.6, 11.8, 12.0, 12.2, 12.4, 12.6, 12.8, 13.1, 13.3, 13.5, 13.8, 14.0, 14.3, 14.6, 14.9, 15.2, 15.5, 15.9, 16.4, 16.9, 17.4, 18.0, 18.6, 19.2, 19.9, 20.6, 21.4, 22.2, 23.1, 24.0, 24.5, 25.0, 25.4, 25.8, 26.1, 26.5, 26.8, 27.2, 27.5, 27.9, 28.2, 28.6, 28.9, 29.3, 29.7, 30.0, 30.4, 30.7, 31.1, 31.5, 32.0, 32.5, 32.9, 33.4, 34.0, 34.5, 35.1, 35.7, 36.3, 37.2, 38.2, 39.4, 40.8, 42.4, 44.4, 47.3, 49.8, 52.1, 53.9, 55.9, 57.8, 59.8, 61.6, 63.2, 64.9, 66.6, 68.5, 70.5, 72.9, 76.4, 92.6],
           "sell": [2.3, 6.0, 6.8, 7.5, 7.7, 8.1, 8.3, 8.8, 8.8, 9.3, 9.8, 10.3, 10.7, 11.1, 11.5, 11.9, 12.4, 12.8, 13.4, 13.8, 14.2, 14.6, 14.9, 15.3, 15.7, 16.0, 16.3, 16.5, 16.7, 16.9, 17.0, 17.1, 17.3, 17.4, 17.5, 17.7, 17.8, 17.8, 17.8, 18.0, 18.2, 18.5, 18.7, 18.9, 19.2, 19.4, 19.7, 19.9, 20.1, 20.3, 20.6, 20.8, 21.0, 21.2, 21.4, 21.6, 21.7, 22.0, 22.1, 22.3, 22.5, 22.7, 22.8, 22.8, 23.1, 23.4, 23.7, 23.9, 24.1, 24.4, 24.7, 25.0, 25.3, 25.7, 26.0, 26.4, 26.7, 27.1, 27.5, 28.0, 28.5, 29.1, 29.6, 30.3, 30.9, 31.6, 32.4, 33.2, 34.1, 35.2, 36.4, 37.7, 39.1, 40.7, 42.6, 44.8, 47.5, 50.7, 54.7, 61.2, 89.0]},
    "us": {"buy": [5.8, 8.0, 8.1, 8.3, 8.5, 8.8, 9.0, 9.3, 9.6, 9.8, 10.1, 10.3, 10.6, 10.9, 11.1, 11.4, 11.7, 11.9, 12.2, 12.5, 12.8, 13.1, 13.4, 13.7, 14.0, 14.4, 14.8, 15.2, 15.6, 16.1, 16.7, 17.4, 18.1, 18.9, 19.6, 20.3, 21.0, 21.7, 22.4, 23.1, 23.8, 24.3, 24.8, 25.3, 25.7, 26.1, 26.4, 26.8, 27.2, 27.5, 27.9, 28.3, 28.6, 29.0, 29.3, 29.7, 30.0, 30.4, 30.7, 31.1, 31.5, 31.9, 32.3, 32.8, 33.4, 34.0, 34.6, 35.3, 36.0, 36.9, 37.8, 39.0, 40.4, 41.9, 43.6, 45.6, 48.1, 50.3, 52.0, 53.3, 54.6, 55.8, 56.9, 58.1, 59.2, 60.4, 61.5, 62.5, 63.5, 64.6, 65.6, 66.7, 67.7, 68.9, 70.0, 71.3, 72.7, 74.3, 76.5, 79.5, 94.1],
           "sell": [2.3, 5.5, 6.3, 6.8, 7.2, 7.7, 8.0, 8.3, 8.5, 8.8, 9.2, 9.7, 10.1, 10.5, 10.8, 11.2, 11.6, 11.9, 12.4, 12.8, 13.1, 13.6, 13.9, 14.2, 14.5, 14.8, 15.1, 15.5, 15.8, 16.1, 16.4, 16.6, 16.8, 17.0, 17.1, 17.3, 17.5, 17.7, 17.8, 17.9, 18.1, 18.4, 18.7, 18.9, 19.2, 19.4, 19.7, 19.9, 20.2, 20.4, 20.7, 20.9, 21.1, 21.3, 21.5, 21.7, 21.8, 22.0, 22.1, 22.3, 22.5, 22.7, 22.8, 22.8, 23.1, 23.3, 23.6, 23.8, 24.0, 24.3, 24.6, 24.8, 25.1, 25.4, 25.8, 26.1, 26.5, 26.9, 27.3, 27.8, 28.3, 28.8, 29.4, 30.1, 30.7, 31.4, 32.1, 33.0, 33.9, 34.9, 36.0, 37.3, 38.6, 40.2, 41.9, 43.7, 45.9, 48.4, 51.7, 56.5, 87.0]},
    "crypto": {"buy": [7.6, 8.0, 8.3, 8.5, 8.7, 8.8, 8.9, 9.0, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.9, 10.0, 10.0, 10.1, 10.3, 10.4, 10.5, 10.6, 10.7, 10.8, 10.9, 11.1, 11.2, 11.4, 11.5, 11.6, 11.8, 11.9, 12.1, 12.3, 12.4, 12.6, 12.8, 13.0, 13.2, 13.5, 13.7, 14.0, 14.2, 14.5, 14.9, 15.2, 15.5, 16.0, 16.6, 17.2, 18.1, 19.1, 20.3, 21.3, 22.7, 24.0, 24.5, 24.9, 25.2, 25.5, 25.7, 26.0, 26.2, 26.5, 26.7, 27.0, 27.2, 27.4, 27.7, 27.9, 28.2, 28.5, 28.9, 29.2, 29.6, 29.8, 30.1, 30.5, 30.8, 31.2, 31.6, 32.1, 32.5, 33.0, 33.6, 34.1, 34.8, 35.4, 36.2, 37.1, 38.6, 40.2, 42.0, 45.0, 49.9, 53.4, 56.9, 61.2, 65.5, 70.4, 86.0],
           "sell": [3.1, 5.2, 5.7, 6.3, 6.7, 7.2, 7.5, 7.7, 7.7, 8.0, 8.2, 8.3, 8.5, 8.8, 8.8, 9.0, 9.5, 9.8, 10.2, 10.7, 11.0, 11.3, 11.8, 12.4, 12.9, 13.5, 13.8, 14.3, 14.9, 15.3, 15.7, 15.9, 16.2, 16.2, 16.2, 16.5, 16.5, 16.5, 16.7, 16.7, 16.7, 16.7, 16.9, 17.0, 17.0, 17.1, 17.3, 17.3, 17.3, 17.3, 17.5, 17.5, 17.6, 17.8, 17.8, 17.8, 17.8, 17.8, 18.0, 18.2, 18.4, 18.6, 18.8, 19.0, 19.2, 19.4, 19.7, 19.8, 20.1, 20.3, 20.6, 20.9, 21.2, 21.5, 21.7, 21.9, 22.3, 22.6, 22.8, 23.2, 23.7, 24.2, 24.6, 24.9, 25.5, 26.1, 26.8, 27.4, 28.4, 29.5, 30.4, 31.7, 33.2, 34.9, 36.7, 39.2, 42.3, 46.4, 51.9, 60.6, 84.0]},
}


def to100(raw, mkt, side):
    e = np.asarray(QT[mkt][side])
    return np.clip(np.searchsorted(e[1:-1], np.round(raw, 1), "right") * 100 / 99, 0, 100)


def final_scores(by, se, on, age, mkt):
    """
    원점수 → 카드에 보이는 점수. 매도는 과거 분포에서의 자리(백분위).
    매수는 백분위에서 시작해 ① 신호(일·주·월 모두 매수)가 없으면 반으로, ② 신호가 오래될수록 최대 40%, ③ 매도 점수가 70을 넘을수록 최대 70% 깎는다
    """
    s = to100(se, mkt, "sell")
    b = to100(by, mkt, "buy") * np.where(on, .6 + .4 * np.exp(-np.maximum(age, 0) / 15), .5) * (1 - .7 * np.clip((s - 70) / 30, 0, 1))
    return b, s


def raw_scores(g, on, age, gain, dev, wave=(.3, 0.0, .5, .5)):
    """g: blend 결과. wave: wave_parts 결과. on: 일·주·월 슈퍼트렌드 모두 매수, age: 신호 뒤 봉 수, gain: 신호 뒤 상승률, dev: 20일선 이격. returns (매수, 매도) 원점수 0~100"""
    f = np.exp(-max(age, 0) / 10) if on else 0.0
    far, up = min(max(dev, 0) / .5, 1), min(max(gain, 0), 1) if on else 0.0
    cool = max(0.0, 1 - g["매도_과열"] - .5 * far - .5 * up)
    buy = P_BUY["신호"] * on + P_BUY["신선"] * f + P_BUY["안과열"] * cool * (1 if on else .4) + sum(P_BUY[k] * g["매수_" + k] for k in BUY if k in P_BUY) + P_BUY["파동"] * wave[0] + P_BUY["목표"] * wave[1]
    sell = P_SELL["과열"] * g["매도_과열"] + P_SELL["이격"] * far + P_SELL["상승"] * up + P_SELL["둔화"] * g["매도_둔화"] + P_SELL["파동"] * wave[2] + P_SELL["목표"] * wave[3]
    return float(buy), float(sell)


# 엘리어트 파동은 ewave.py에서 센다
def _price(v):
    return float(f"{v:.6g}")


def scorecard(d, w, m, mkt, week_closed=False, month_closed=False) -> dict:
    """
    카드 한 종목의 점수와 파동. d/w/m: 날짜 인덱스의 일·주·월봉(마지막 봉은 진행 중이어도 됨)
      매수점수·매도점수  과거 같은 시장의 종목·날짜와 견준 0~100
      과열일/주/월      과열 지표 6개 중 켜진 수 · RSI주/월
      추세경과·추세시작  일·주·월 슈퍼트렌드가 모두 매수가 된 뒤 봉 수(0 = 오늘)와 그날(YYMMDD)
      파동점수          점수에 들어간 매수 파동/매수 목표/매도 파동/매도 목표 (각 10점 만점)
      파동·파동목표1·2·파동무효·파동점, 신호파동·신호목표1·2(추세가 모두 매수가 된 날 기준)
    """
    out = {}
    if len(d) < 60:
        return out
    c = d["close"].to_numpy(float)
    on = np.zeros(len(c), bool)
    if w is not None and m is not None and min(len(w), len(m)) > 22:
        T, _ = supertrend(*(d[k].to_numpy(float) for k in ("high", "low", "close")))
        on = (T == 1) & (_done_state(d, w, "W-SUN", week_closed) == 1) & (_done_state(d, m, "M", month_closed) == 1)
    age, gain, st = signal_age(on, c)
    b, s, dv, ln = ind40(d)
    D = np.r_[[b[-1, _pos(BUY, k)].mean() for k in BUY], [s[-1, _pos(SELL, k)].mean() for k in SELL]]
    W, M = (None if x is None else last_groups(x) for x in (w, m))
    wv, wave_at = ewave.fields(d)
    r0 = wave_at(len(c) - 1) or {"c": 0, "T2": np.nan}
    stops = [chandelier(*(d[k].to_numpy(float) for k in ("high", "low", "close"))), ln[-1]]
    if w is not None and len(w) > 22:  # 마지막으로 마감된 주봉의 추세선
        k = -1 if week_closed else -2
        t, x = supertrend(*(w[y].to_numpy(float) for y in ("high", "low", "close")))
        stops.append(x[k] if t[k] == 1 else np.nan)
    stops = [v for v in stops if v == v and 0 < v < c[-1]]
    wp = wave_parts(r0["c"], r0["T2"] / c[-1] - 1, 1 - max(stops) / c[-1] if stops else .1)
    by, se = raw_scores(blend(D, W, M), bool(on[-1]), age[-1], gain[-1] if on[-1] else 0.0, np.nan_to_num(dv[-1]), wp)
    b100, s100 = final_scores(by, se, bool(on[-1]), age[-1], mkt)
    out["매수점수"], out["매도점수"] = int(round(float(b100))), int(round(float(s100)))
    for k, x in (("일", D), ("주", W), ("월", M)):
        if x is not None:
            out["과열" + k] = int(round(x[GN.index("매도_과열")] * len(SELL["과열"])))
    for k, per in (("RSI주", "W-SUN"), ("RSI월", "M")):
        x = w if k == "RSI주" else m
        if x is not None and len(x) > 15:
            q = np.diff(x["close"].to_numpy(float), prepend=float(x["close"].iloc[0]))
            u, v = rma(np.clip(q, 0, None), 14)[-1], rma(np.clip(-q, 0, None), 14)[-1]
            out[k] = 100 - 100 / (1 + u / max(v, 1e-12))
    out.update(wv)
    # 점수에 들어간 파동·목표 점수: 매수 파동/매수 목표/매도 파동/매도 목표 (각 10점 만점)
    out["파동점수"] = "/".join(str(round(10 * v)) for v in wp)
    if on[-1]:
        i = int(st[-1])
        if i > 0:
            out.update({"추세경과": int(age[-1]), "추세시작": int(f"{d.index[i]:%y%m%d}"), "추세가": _price(c[i])})
            if i > 30:
                r = wave_at(i)
                if r:
                    out["신호파동"] = r["c"]
                    for k, x in (("신호목표1", r["T1"]), ("신호목표2", r["T2"])):
                        if x == x:
                            out[k] = _price(x)
    return out
