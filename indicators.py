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


def signals(day: pd.DataFrame, week: pd.DataFrame | None = None, month: pd.DataFrame | None = None,
            week_closed: bool = False) -> dict:
    """
    각 DataFrame은 시간순 high/low/close 열. 마지막 봉은 진행 중이어도 됨(트레이딩뷰 화면과 같음).
    week_closed: 마지막 주봉이 이미 마감됐는지. 매도 판단은 마감된 주봉만 쓴다.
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
        if tag == "주":
            k = -1 if week_closed else -2
            out["ST주확정"] = int(tr[k])  # 마지막으로 마감된 주봉 기준
            if tr[k] == 1 and line[k] > 0:  # 이번 주 종가가 이 선 아래로 끝나면 주봉 매도 전환
                out["주간매도선"] = float(line[k])
                out["매도선거리"] = (c[-1] / line[k] - 1) * 100
    for tag, df in (("", day), ("주", week), ("월", month)):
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
    # 일·주·월 SQZ가 모두 연초록 + 일·주 ST 매수. 2 = 월봉 ST까지 매수, 1 = 월봉 ST는 아직 매도(전환 전)
    tri = all(out.get(k) == LIME for k in ("SQZ색", "SQZ주색", "SQZ월색"))
    out["삼중신호"] = (2 if out.get("ST월") == 1 else 1) if (tri and out.get("ST일") == 1 and out.get("ST주") == 1) else 0
    out.pop("_색_어제", None)
    return out


# =========================================================
# 보조지표 (스크리너용 — 모두 마지막 봉 기준 값 하나)
# =========================================================
def _ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _since_cross(state):
    """1/-1 상태가 마지막으로 바뀐 뒤 봉 수. 계산 불가(0)에서 바뀐 거면 진짜 교차가 아니므로 NaN"""
    k = bars_since_change(state)
    if np.isnan(k) or state[len(state) - 2 - int(k)] == 0:
        return np.nan
    return k


def adx(h, l, c, n=14):
    """Wilder ADX (트레이딩뷰 ta.dmi와 같은 RMA 방식)"""
    up, dn = np.diff(h, prepend=np.nan), -np.diff(l, prepend=np.nan)
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pdm[0] = mdm[0] = 0.0
    atr = rma(true_range(h, l, c), n)
    with np.errstate(invalid="ignore", divide="ignore"):
        pdi, mdi = 100 * rma(pdm, n) / atr, 100 * rma(mdm, n) / atr
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    dx = dx[~np.isnan(dx)]
    if len(dx) < n:
        return np.nan, np.nan, np.nan
    return rma(dx, n)[-1], pdi[-1], mdi[-1]


def stoch3(h, l, c) -> str:
    """스토캐스틱 단기(5-3-3)·중기(10-6-6)·장기(20-12-12). 칸마다 '날수:값'이고 |로 잇는다.
    날수: +3 = %K가 %D 위(상승)로 바뀐 지 3일째, -2 = 아래(하락)로 바뀐 지 2일째. 값: %K 0~100. 봉이 모자라면 빈칸"""
    H, L, C = pd.Series(h), pd.Series(l), pd.Series(c)
    o = []
    for n, a, b in ((5, 3, 3), (10, 6, 6), (20, 12, 12)):
        lo, hi = L.rolling(n).min(), H.rolling(n).max()
        f = ((C - lo) / (hi - lo).where(hi > lo) * 100).where(hi.isna() | (hi > lo), 50.0)
        k = f.rolling(a).mean()
        ok = k.rolling(b).mean().notna()
        up = (k > k.rolling(b).mean())[ok].to_numpy()
        if len(up) < 2:
            o.append("")
            continue
        d = np.flatnonzero(up != up[-1])
        n_ = len(up) - (d[-1] + 1 if len(d) else 0)
        o.append(f"{n_ if up[-1] else -n_}:{k.iloc[-1]:.0f}")
    return "|".join(o)


def extras(day: pd.DataFrame, rs_bars=(63, 126, 189, 252), vol_now=None) -> dict:
    """
    day: 시간순 high/low/close(+volume) 일봉. 반환 열
      거래량비율   오늘 거래량 ÷ 직전 20일 평균 (2 = 평소의 2배)
      ATR%        14일 ATR ÷ 종가 × 100 (하루 평균 변동폭)
      ADX         14일 추세 강도 (25 이상 = 뚜렷한 추세)  · DI방향 1=상승 우위, -1=하락 우위
      MACD        1 = MACD선이 시그널 위, -1 = 아래 (12, 26, 9) · MACD_경과 = 마지막 교차 후 봉 수
      MACD히스토%  (MACD − 시그널) ÷ 종가 × 100
      볼밴위치    볼린저(20, 2) 안 위치 0 = 하단, 100 = 상단 · 볼밴폭% = 밴드 폭 ÷ 중심선 × 100
      골든크로스  1 = 50일선 > 200일선, -1 = 아래 · 골든크로스_경과 = 교차 후 봉 수
      정배열      1 = 종가 > 20일 > 60일 > 120일선
      스토        스토캐스틱 단기·중기·장기 방향과 값 (stoch3)
      _rs         상대강도 원점수 (시장 안 순위 RS점수로 바꿔 씀)
    vol_now: 오늘 거래량을 따로 줄 때 (코인처럼 마지막 봉이 진행 중일 때)
    """
    h, l, c = ohlc(day)
    N = len(c)
    out = {}
    if N < 30:
        return out
    last = c[-1]
    s = pd.Series(c)

    if "volume" in day:
        v = day["volume"].to_numpy(float)
        base = v[-21:-1]  # 오늘(마지막 봉) 뺀 직전 20봉
        cur = v[-1] if vol_now is None else vol_now
        avg = np.nanmean(base) if len(base) else np.nan
        out["거래량비율"] = cur / avg if avg and avg > 0 and not np.isnan(cur) else np.nan

    atr = rma(true_range(h, l, c), 14)
    out["ATR%"] = atr[-1] / last * 100

    a, pdi, mdi = adx(h, l, c)
    out["ADX"] = a
    if not np.isnan(pdi):
        out["DI방향"] = 1 if pdi >= mdi else -1

    macd = _ema(c, 12) - _ema(c, 26)
    sig = _ema(macd, 9)
    state = np.where(macd >= sig, 1, -1)
    state[:34] = 0  # 계산 안정 전 구간
    if N > 35:
        out["MACD"] = int(state[-1])
        out["MACD_경과"] = _since_cross(state)
        out["MACD히스토%"] = (macd[-1] - sig[-1]) / last * 100

    out["스토"] = stoch3(h, l, c)

    mid = s.rolling(20).mean().to_numpy()
    sd = s.rolling(20).std(ddof=0).to_numpy()
    if not np.isnan(sd[-1]) and sd[-1] > 0:
        out["볼밴위치"] = (last - (mid[-1] - 2 * sd[-1])) / (4 * sd[-1]) * 100
        out["볼밴폭%"] = 4 * sd[-1] / mid[-1] * 100

    if N >= 200:
        m50, m200 = s.rolling(50).mean().to_numpy(), s.rolling(200).mean().to_numpy()
        gc = np.where(m50 > m200, 1, -1)
        gc[np.isnan(m200)] = 0
        out["골든크로스"] = int(gc[-1])
        out["골든크로스_경과"] = _since_cross(gc)
    if N >= 120:
        m = [c[-k:].mean() for k in (20, 60, 120)]
        out["정배열"] = int(last > m[0] > m[1] > m[2])

    # IBD 방식 상대강도: 최근 3개월에 두 배 가중
    r = [(last / c[-1 - k] - 1) if N > k else np.nan for k in rs_bars]
    if not np.isnan(r[0]):
        w = [2, 1, 1, 1]
        got = [(x, wi) for x, wi in zip(r, w) if not np.isnan(x)]
        out["_rs"] = sum(x * wi for x, wi in got) / sum(wi for _, wi in got)
    return out


def add_rs(df: pd.DataFrame) -> pd.DataFrame:
    """_rs 원점수를 시장 안 백분위(1~99) RS점수로 바꾼다. 99 = 상위 1%"""
    if "_rs" in df:
        base = df["_rs"].where(df["시장"] != "ETF") if "시장" in df else df["_rs"]  # ETF는 순위에서 빼고, 주식 순위 어디쯤인지로 매긴다
        df["RS점수"] = (base.rank(pct=True) * 98 + 1).round()
        etf = base.isna() & df["_rs"].notna()
        if etf.any():
            df.loc[etf, "RS점수"] = (np.searchsorted(np.sort(base.dropna()), df.loc[etf, "_rs"]) / max(base.notna().sum(), 1) * 98 + 1).round()
        df = df.drop(columns="_rs")
    return df


# =========================================================
# 매도·손절에 쓰는 가격선과 추가 지표 (트레이딩뷰 기본 설정과 같은 식)
# =========================================================
def chandelier(h, l, c, n=22, mult=3.0):
    """Chandelier Exit(22, 3, 종가 기준). returns 현재 방향의 선 — 가격이 선 위면 보유, 아래면 이탈"""
    a = rma(true_range(h, l, c), n) * mult
    hi, lo = pd.Series(c).rolling(n).max().to_numpy(), pd.Series(c).rolling(n).min().to_numpy()
    up, dn, d = np.nan, np.nan, 1
    for i in range(len(c)):
        if np.isnan(a[i]) or np.isnan(hi[i]):
            continue
        u, w = hi[i] - a[i], lo[i] + a[i]
        if not np.isnan(up):
            d = 1 if c[i] > dn else -1 if c[i] < up else d
            u = max(u, up) if c[i - 1] > up else u
            w = min(w, dn) if c[i - 1] < dn else w
        up, dn = u, w
    return up if d == 1 else dn


def atr_trail(h, l, c, n=14, mult=3.0):
    """ATR 추적 손절선(14, 3배): 오르는 동안 따라 올라가고, 종가가 선을 넘으면 반대편으로 바뀐다"""
    a, ts = rma(true_range(h, l, c), n) * mult, np.nan
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        if np.isnan(ts):
            ts = c[i] - a[i]
        elif c[i] > ts and c[i - 1] > ts:
            ts = max(ts, c[i] - a[i])
        elif c[i] < ts and c[i - 1] < ts:
            ts = min(ts, c[i] + a[i])
        else:
            ts = c[i] - a[i] if c[i] > ts else c[i] + a[i]
    return ts


def psar(h, l, step=0.02, top=0.2):
    """파라볼릭 SAR(0.02, 0.02, 0.2)의 마지막 값"""
    up, sar, ep, af = True, l[0], h[0], step
    for i in range(1, len(h)):
        sar += af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[max(i - 2, 0)])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, top)
        else:
            sar = max(sar, h[i - 1], h[max(i - 2, 0)])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, top)
    return sar


def pivots(h, l, last, k=5, look=250):
    """좌우 k봉보다 높은 고점·낮은 저점 가운데 지금 가격에서 가장 가까운 저항선과 지지선"""
    H, L = pd.Series(h[-look:]), pd.Series(l[-look:])
    top = H[(H == H.rolling(2 * k + 1, center=True).max())]
    bot = L[(L == L.rolling(2 * k + 1, center=True).min())]
    r, s = top[top > last * 1.005], bot[bot < last * 0.995]
    return (float(s.max()) if len(s) else np.nan), (float(r.min()) if len(r) else np.nan)


def levels(day: pd.DataFrame, closed=True) -> dict:
    """
    closed: 마지막 봉이 마감됐는지. 직전 저가와 5봉 저가는 마감된 봉만 쓴다.
      앵커VWAP    최근 120봉 최저가 봉부터 지금까지의 거래량 가중 평균가 (일봉 값으로 계산)
      OBV상태     2 = 20봉 최고, 1 = 20봉 평균 위, -1 = 아래
      RSI다이버전스 1 = 최근 5봉 종가 고점은 그 전 35봉보다 높은데 RSI 고점은 3 이상 낮음
    """
    h, l, c = ohlc(day)
    n, out = len(c), {}
    if n < 40:
        return out
    S, last = pd.Series(c), c[-1]
    e = [_ema(c, k)[-1] for k in (20, 50, 200)]
    out["EMA20이격"], out["EMA50이격"] = (last / e[0] - 1) * 100, (last / e[1] - 1) * 100
    if n >= 200:
        out["EMA배열"] = 1 if last > e[0] > e[1] > e[2] else -1 if last < e[0] < e[1] < e[2] else 0
    out["샹들리에"], out["ATR추적선"], out["PSAR"] = chandelier(h, l, c), atr_trail(h, l, c), psar(h, l)
    out["돈치안20고"], out["돈치안20저"], out["돈치안10저"] = h[-21:-1].max(), l[-21:-1].min(), l[-11:-1].min()
    q = n if closed else n - 1  # 마감된 봉 수
    out["전봉저가"], out["5봉저가"] = l[q - 1], l[q - 5:q].min()
    out["지지선"], out["저항선"] = pivots(h, l, last)
    d = S.diff().fillna(0)
    up, dn = rma(d.clip(lower=0).to_numpy(), 14), rma((-d.clip(upper=0)).to_numpy(), 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = pd.Series(100 - 100 / (1 + up / np.where(dn == 0, 1e-12, dn)))
    out["RSI다이버전스"] = int(c[-5:].max() > c[-40:-5].max() and r[-5:].max() < r[-40:-5].max() - 3)
    if "volume" in day:
        v = np.nan_to_num(day["volume"].to_numpy(float))
        obv = pd.Series(np.sign(d) * v).cumsum()
        if v[-60:].sum() > 0:
            x = obv.iloc[-1]
            out["OBV상태"] = 2 if x >= obv.tail(20).max() else 1 if x > obv.tail(20).mean() else -1
            k = max(n - 120, 0) + int(np.argmin(l[-120:]))
            if v[k:].sum() > 0:
                out["앵커VWAP"] = float((((h + l + c) / 3)[k:] * v[k:]).sum() / v[k:].sum())
    return out


# =========================================================
# 기본 매수 규칙과 ASTRA 매도 상태 (GPT 아스트라 문서) — 마감된 봉만으로 판정
# 기본: 세 시간봉 슈퍼트렌드가 모두 매수 + 가장 짧은 봉 SQZMOM이 연빨강이 아님
# =========================================================
def _done_state(low, htf, per, last_closed):
    """짧은 봉마다 '그 봉 마감 시점에 이미 마감된' 가장 최근 상위 봉의 슈퍼트렌드. 0 = 알 수 없음"""
    T, _ = supertrend(*ohlc(htf))
    lp, hp = low.index.to_period(per).astype("int64"), htf.index.to_period(per).astype("int64")
    lp, hp = np.asarray(lp), np.asarray(hp)
    end = np.r_[lp[1:] != lp[:-1], bool(last_closed)]  # 상위 봉의 마지막 봉인지
    k = np.where(end, np.searchsorted(hp, lp, "right"), np.searchsorted(hp, lp, "left")) - 1
    return np.where(k >= ST_LEN + 1, T[np.maximum(k, 0)], 0)


def base_rule(low, mid, high, pers, closed, mid_closed, high_closed, stamp) -> dict:
    """
    low/mid/high: 날짜 인덱스의 짧은·중간·긴 봉. closed: 각 마지막 봉이 마감됐는지. stamp(t): 봉 시각 → 한국 시간 마감 시각
      기본신호  2 = 마감된 봉으로 확정, 1 = 진행 중인 봉까지 봐야 충족(잠정), -1 = 확정됐지만 진행 중인 봉이 조건을 벗어남, 0 = 아님
      기본경과  확정된 뒤 지난 봉 수 (0 = 가장 최근 마감 봉에서 새로 확정), 기본시각 = 확정된 봉의 마감 시각(YYMMDDHHMM), 기본가 = 그 종가
      ASTRA     3 = 전량매도 조건(슈퍼트렌드 하나라도 매도 확정), 2 = 분할익절 조건(모멘텀 약화 + 직전 저가 이탈), 1 = 매도 주의(모멘텀 약화), 0 = 보유
    """
    if min(len(low), len(mid), len(high)) < ST_LEN + 3:
        return {}
    h, l, c = ohlc(low)
    T, _ = supertrend(h, l, c)
    _, col, _, _ = sqzmom(h, l, c)
    M, H = _done_state(low, mid, pers[0], closed and mid_closed), _done_state(low, high, pers[1], closed and high_closed)
    q = len(c) - 1 if closed else len(c) - 2
    if 0 in (T[q], M[q], H[q], col[q]):
        return {}
    ok = (T == 1) & (M == 1) & (H == 1) & (col != RED) & (col != 0)
    now = (T[-1] == 1 and supertrend(*ohlc(mid))[0][-1] == 1 and supertrend(*ohlc(high))[0][-1] == 1 and col[-1] not in (0, RED))
    out = {"기본신호": (2 if now else -1) if ok[q] else (1 if now else 0)}
    if ok[q]:
        s = q
        while s > 0 and ok[s - 1]:
            s -= 1
        if s > 0 and 0 not in (T[s - 1], M[s - 1], H[s - 1], col[s - 1]):
            out.update({"기본경과": q - s, "기본시각": int(stamp(low.index[s])), "기본가": float(c[s])})
    weak = col[q] in (GREEN, RED)
    out["ASTRA"] = 3 if -1 in (T[q], M[q], H[q]) else 2 if weak and c[q] < l[q - 1] else 1 if weak else 0
    return out


# =========================================================
# 보완 매수 규칙: 삼중 신호 → 5일선까지 눌림 → 과열 아님(웨이브트렌드<60) → 시장(지수>120일선)
# =========================================================
def _mid(h, l, n):
    return ((pd.Series(h).rolling(n).max() + pd.Series(l).rolling(n).min()) / 2).to_numpy()


def ichimoku_state(h, l, c):
    """삼역호전(전환선>기준선, 구름 위, 후행스팬 위)=1, 구름 아래=-1, 그 사이=0. 계산 불가면 None. + 기준선 배열"""
    kijun = _mid(h, l, 26)
    if len(c) < 78:
        return None, kijun
    tenkan = _mid(h, l, 9)
    a, b = ((tenkan + kijun) / 2)[-27], _mid(h, l, 52)[-27]
    top, bot = max(a, b), min(a, b)
    if c[-1] > top and tenkan[-1] > kijun[-1] and c[-1] > c[-27]:
        return 1, kijun
    return (-1 if c[-1] < bot else 0), kijun


def wavetrend(h, l, c, n1=10, n2=21):
    ap = (h + l + c) / 3
    es = _ema(ap, n1)
    d = _ema(np.abs(ap - es), n1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = np.nan_to_num((ap - es) / (0.015 * d))
    return _ema(ci, n2)


def _htf_asof(day, htf, per, idx):
    """상위 봉(완성봉 + 그날까지의 진행 중 봉)으로 본 ST 상태와 SQZ 색. idx: 계산할 일봉 위치들"""
    dp, hp = day.index.to_period(per), htf.index.to_period(per)
    H, L, C = ohlc(htf)
    trend, _ = supertrend(H, L, C)
    val, _, _, _ = sqzmom(H, L, C)
    dh, dl, dc = ohlc(day)
    out = []
    for i in idx:
        k = int((hp < dp[i]).sum())  # 완성된 상위 봉 수
        if k < ST_LEN + 4:
            out.append((0, 0))
            continue
        s = i
        while s > 0 and dp[s - 1] == dp[i]:
            s -= 1
        h, l, c = np.r_[H[:k], dh[s:i + 1].max()], np.r_[L[:k], dl[s:i + 1].min()], np.r_[C[:k], dc[i]]
        out.append((int(supertrend(h, l, c)[0][-1]), int(sqzmom(h[-40:], l[-40:], c[-40:])[1][-1])))
    return out


def entry(day, week, month, wait=20) -> dict:
    """
    day/week/month: 날짜 인덱스. 반환
      진입유형  1 = 월봉 ST 전환 전 신호, 2 = 월봉까지 전부 매수 신호 (최근 wait봉 안), 0 = 없음
      신호후일수 가장 최근 신호가 뜬 뒤 지난 봉 수
      _눌림     2 = 신호 뒤 처음으로 5일선에 닿음(오늘 또는 직전 봉), 1 = 아직 안 닿아 기다리는 중, 0 = 해당 없음
    """
    h, l, c = ohlc(day)
    n = len(c)
    out = {"진입유형": 0, "_눌림": 0}
    if n < 80 or week is None or month is None or len(week) < 30 or len(month) < 30:
        return out
    T, _ = supertrend(h, l, c)
    _, col, _, _ = sqzmom(h, l, c)
    ma5 = pd.Series(c).rolling(5).mean().to_numpy()
    idx = list(range(n - wait - 2, n))
    if not any(T[i] == 1 and col[i] == LIME for i in idx[1:]):
        return out
    W, M = _htf_asof(day, week, "W-SUN", idx), _htf_asof(day, month, "M", idx)
    kind = [(1 if m[0] == -1 else 2) if (T[i] == 1 and col[i] == LIME and w == (1, LIME) and m[1] == LIME and m[0]) else 0
            for i, w, m in zip(idx, W, M)]
    best = {}
    for j in range(1, len(idx)):
        if not kind[j] or kind[j] == kind[j - 1]:
            continue
        i, state = idx[j], 1
        for q in range(i + 1, n):
            if T[q] == -1:
                state = 0
                break
            if l[q] <= ma5[q]:
                state = 2 if q >= n - 2 else 0
                break
        old = best.get(kind[j], (0, 0))
        best[kind[j]] = (max(old[0], state), n - 1 - i)
    for k in sorted(best, key=lambda k: (-best[k][0], k)):
        out.update({"진입유형": k, "신호후일수": best[k][1], "_눌림": best[k][0]})
        break
    return out


def ichi_extras(day, week, week_closed=False) -> dict:
    out = {}
    h, l, c = ohlc(day)
    if len(c) > 60:
        out["웨이브트렌드"] = float(wavetrend(h, l, c)[-1])
    st, _ = ichimoku_state(h, l, c)
    if st is not None:
        out["이치모쿠일"] = st
    if week is not None and len(week) > 30:
        wh, wl, wc = ohlc(week)
        st, kj = ichimoku_state(wh, wl, wc)
        if st is not None:
            out["이치모쿠주"] = st
        k = -1 if week_closed else -2
        out["주간기준선"] = float(kj[k])
        out["기준선확정"] = 1 if wc[k] > kj[k] else -1  # 마감된 주봉 종가가 기준선 위/아래
    return out


def finish_entry(df: pd.DataFrame, market_up) -> pd.DataFrame:
    """시장 상태를 붙이고 보완매수 확정: 2 = 지금 매수 자리, 1 = 눌림 대기, 0 = 없음"""
    df["시장상승"] = pd.Series(market_up, index=df.index).astype(float)
    if "_눌림" in df:
        ok = (df["시장상승"] == 1) & (df["웨이브트렌드"] < 60)
        df["보완매수"] = np.where((df["_눌림"] == 2) & ok, 2, np.where(df["_눌림"] == 1, 1, 0))
        df = df.rename(columns={"_눌림": "눌림상태"})
    return df


def peak_steps(day: pd.DataFrame, tol=0.003) -> str:
    """
    산 날짜 이후의 최고 종가를 카드에서 찾기 위한 압축 기록: "날짜:종가,날짜:종가,..." (시간순, 종가는 내림차순).
    어떤 날 D 이후의 최고 종가 = 날짜가 D 이상인 첫 항목. 차이가 tol(0.3%) 이하인 항목은 생략한다.
    """
    c = day["close"].to_numpy(float)
    out, top = [], -np.inf
    for i in range(len(c) - 1, -1, -1):
        if c[i] > top * (1 + tol) or i == len(c) - 1:
            out.append(f"{day.index[i]:%Y%m%d}:{c[i]:.10g}")
            top = c[i]
    return ",".join(reversed(out))
