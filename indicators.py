"""
트레이딩뷰와 같은 계산식의 지표.

- Supertrend: KivancOzbilgic 'SuperTrend' / ta.supertrend 방식
  ATR = RMA(True Range, period), source = hl2
- Squeeze Momentum: LazyBear 'Squeeze Momentum Indicator [LazyBear]' 원본
  ※ 원본 코드는 볼린저 밴드 폭에 BB 배수가 아니라 KC 배수를 쓴다
     (dev = multKC * stdev). 원본과 똑같이 맞추려고 그대로 따른다.

사용자 설정: Supertrend(20, hl2, 3), SQZ(BB 12, 2 / KC 12, 1.5, TrueRange 사용)
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ST_LEN, ST_MULT = 20, 3.0
BB_LEN, BB_MULT, KC_LEN, KC_MULT = 12, 2.0, 12, 1.5
LAZYBEAR_ORIGINAL = True  # True면 BB 폭에 KC_MULT 사용(원본 그대로)

# SQZ 색 코드: 2=연한초록(lime) 1=초록(green) -1=빨강(red) -2=적갈(maroon)
LIME, GREEN, RED, MAROON = 2, 1, -1, -2


def true_range(h, l, c):
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    tr[0] = h[0] - l[0]
    return tr


def rma(x, n):
    """Pine ta.rma: 처음 n개 단순평균으로 시작, 이후 (prev*(n-1)+x)/n"""
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    out[n - 1] = np.mean(x[:n])
    for i in range(n, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def supertrend(h, l, c, n=ST_LEN, mult=ST_MULT):
    """returns trend(1/-1, 계산 불가 구간 0), line(현재 추세선)"""
    atr = rma(true_range(h, l, c), n)
    src = (h + l) / 2
    N = len(c)
    trend = np.zeros(N, dtype=int)
    line = np.full(N, np.nan)
    up_p = dn_p = np.nan
    t_p = 1
    for i in range(N):
        if np.isnan(atr[i]):
            continue
        up = src[i] - mult * atr[i]
        dn = src[i] + mult * atr[i]
        if not np.isnan(up_p):
            up = max(up, up_p) if c[i - 1] > up_p else up
            dn = min(dn, dn_p) if c[i - 1] < dn_p else dn
            t = 1 if (t_p == -1 and c[i] > dn_p) else (-1 if (t_p == 1 and c[i] < up_p) else t_p)
        else:
            t = 1
        trend[i] = t
        line[i] = up if t == 1 else dn
        up_p, dn_p, t_p = up, dn, t
    return trend, line


def _linreg_last(y, n):
    """Pine ta.linreg(y, n, 0): 최근 n개 회귀직선의 마지막 값"""
    out = np.full(len(y), np.nan)
    if len(y) < n:
        return out
    w = sliding_window_view(y, n)
    t = np.arange(n)
    st, st2 = t.sum(), (t * t).sum()
    sy = w.sum(axis=1)
    sty = w @ t
    b = (n * sty - st * sy) / (n * st2 - st * st)
    a = (sy - b * st) / n
    out[n - 1:] = a + b * (n - 1)
    return out


def sqzmom(h, l, c):
    """returns val, color(2/1/-1/-2, 0=계산 불가), sqz_on(bool), sqz_off(bool)"""
    s = pd.Series(c)
    basis = s.rolling(BB_LEN).mean().to_numpy()
    dev = (KC_MULT if LAZYBEAR_ORIGINAL else BB_MULT) * s.rolling(BB_LEN).std(ddof=0).to_numpy()
    ubb, lbb = basis + dev, basis - dev
    ma = s.rolling(KC_LEN).mean().to_numpy()
    rng = pd.Series(true_range(h, l, c)).rolling(KC_LEN).mean().to_numpy()
    ukc, lkc = ma + rng * KC_MULT, ma - rng * KC_MULT
    sqz_on = (lbb > lkc) & (ubb < ukc)
    sqz_off = (lbb < lkc) & (ubb > ukc)
    hh = pd.Series(h).rolling(KC_LEN).max().to_numpy()
    ll = pd.Series(l).rolling(KC_LEN).min().to_numpy()
    x = c - ((hh + ll) / 2 + ma) / 2
    val = _linreg_last(x, KC_LEN)
    prev = np.r_[np.nan, val[:-1]]
    color = np.where(val > 0, np.where(val > prev, LIME, GREEN), np.where(val < prev, RED, MAROON))
    color = np.where(np.isnan(val) | np.isnan(prev), 0, color).astype(int)
    return val, color, sqz_on, sqz_off


def bars_since_change(arr):
    """마지막 값이 바뀐 뒤 몇 봉째인지 (방금 바뀌면 0)"""
    a = np.asarray(arr)
    if len(a) == 0 or a[-1] == 0:
        return np.nan
    k = 0
    for i in range(len(a) - 1, 0, -1):
        if a[i - 1] != a[i]:
            return k
        k += 1
    return np.nan  # 처음부터 같은 값 → 알 수 없음


def ohlc(df):
    return (df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float))


def signals(day: pd.DataFrame, week: pd.DataFrame | None = None, month: pd.DataFrame | None = None) -> dict:
    """
    각 DataFrame은 시간순 high/low/close 열. 마지막 봉은 진행 중이어도 됨(트레이딩뷰 화면과 같음).
    """
    out = {}
    for tag, df, need in (("일", day, ST_LEN + 2), ("주", week, ST_LEN + 2), ("월", month, ST_LEN + 2)):
        if df is None or len(df) < need:
            continue
        h, l, c = ohlc(df)
        tr, line = supertrend(h, l, c)
        if tr[-1] == 0:
            continue
        out[f"ST{tag}"] = int(tr[-1])
        out[f"ST{tag}_경과"] = bars_since_change(tr)
        if tag == "일":
            out["ST일_거리"] = (c[-1] / line[-1] - 1) * 100
    for tag, df in (("", day), ("주", week)):
        if df is None or len(df) < KC_LEN + 3:
            continue
        h, l, c = ohlc(df)
        val, col, on, off = sqzmom(h, l, c)
        if col[-1] == 0:
            continue
        out[f"SQZ{tag}색"] = int(col[-1])
        if tag == "":
            out["SQZ값"] = float(val[-1])
            out["SQZ상태"] = 1 if on[-1] else (-1 if off[-1] else 0)  # 1=스퀴즈 중, -1=해제(밴드 확장), 0=중간
            idx = np.where(on)[0]
            out["스퀴즈해제후"] = (np.nan if on[-1] else (len(on) - 1 - idx[-1]) if len(idx) else np.nan)
            # 어제 기준 조건 (신규 신호 판단용)
            out["_색_어제"] = int(col[-2])
    # 전략 신호
    st_all = all(out.get(k) == 1 for k in ("ST일", "ST주", "ST월"))
    lime = out.get("SQZ색") == LIME
    out["전략신호"] = int(st_all and lime)
    # 오늘 새로 성립: 오늘 성립 & (어제 색이 연초록이 아니었거나 일봉 ST가 오늘 막 전환)
    out["전략신규"] = int(out["전략신호"] == 1 and (out.get("_색_어제") != LIME or out.get("ST일_경과") == 0))
    rel = out.get("스퀴즈해제후")
    out["보완신호"] = int(out.get("ST주") == 1 and out.get("ST월") == 1 and out.get("ST일") == 1
                         and lime and rel is not None and not np.isnan(rel) and rel <= 3)
    out.pop("_색_어제", None)
    return out
