"""종합 점수(총점 0~100): 새로 살 종목을 견주는 점수. 카드의 '총점'과 같다.

배점은 과거 10년(국내 2,574·미국 2,315·코인 173개, 매주)을 2022년 앞뒤로 나눠 양쪽에서 효과가 있던 항목을 크게 잡았다.
시험하지 못한 항목은 재무(과거 재무 자료 없음)와 테마(지금의 테마 명단만 있음)이고, 그래서 배점을 작게 뒀다.
자료가 없는 항목은 절반을 주고 '-'로 표시한다. 자료가 있는 배점이 70점이 안 되면 총점을 내지 않는다.
"""
import numpy as np
import pandas as pd

KEYS = ["일봉", "주봉", "월봉", "단계", "저점대비", "RS", "신고가", "SQZMOM", "거래대금", "테마", "파동", "목표", "변동성", "과열", "시장", "재무"]
W = {"kr": [4, 8, 3, 5, 16, 9, 5, 8, 5, 5, 4, 2, 10, 3, 8, 5],
     "us": [4, 8, 3, 5, 18, 12, 3, 7, 12, 0, 4, 2, 0, 5, 7, 10],
     "crypto": [5, 11, 11, 7, 8, 7, 7, 9, 3, 0, 6, 4, 7, 7, 8, 0]}
ATR = {"kr": (3, 8), "us": (2, 6), "crypto": (4, 10)}
WAVE = {1: .5, 2: .6, 3: 1, 4: .7, 5: .6, 11: .2, 12: .5, 13: .4}
ENTER, LEAVE = 80, 70  # 총점이 80을 넘은 날을 기록하고, 70 아래로 내려가면 지운다


def base(d, year=252) -> dict:
    """일봉에서 뽑는 재료: 1년 최저가 대비(%), 최근 5일 거래대금 / 60일 평균(배)"""
    c = d["close"].to_numpy(float)
    low = (d["low"] if "low" in d else d["close"]).to_numpy(float)
    out = {}
    if len(c) >= 100:
        out["저점대비"] = (c[-1] / np.nanmin(low[-year:]) - 1) * 100
    if len(c) > 60 and "volume" in d:
        v = c * d["volume"].to_numpy(float)
        m = np.nanmean(v[-60:])
        if m > 0:  # 장이 막 열리면 오늘 거래대금이 거의 0이라, 오늘을 뺀 5일과 견줘 큰 쪽을 쓴다
            out["돈비율"] = max(np.nanmean(v[-5:]), np.nanmean(v[-6:-1])) / m
    return out


def breadth(df, key) -> float:
    """거래가 활발한 종목 가운데 60일선(미국·코인은 50일선) 위에 있는 비율"""
    col = {"kr": "MA60이격", "us": "50일선이격", "crypto": "MA50이격"}[key]
    if key == "kr":
        amt = df["평균거래대금_억"] if "평균거래대금_억" in df else df["거래대금_억"]
        ok = (df["시장"] != "ETF") & (amt >= 10)
    elif key == "us":
        ok = df["시총_백만달러"] >= 2000
    else:
        ok = df["거래대금_백만USDT"] >= 1
    x = df.loc[ok, col].dropna()
    return float((x > 0).mean()) if len(x) >= 30 else np.nan


def add(df: pd.DataFrame, key: str):
    """총점과 총점항목(KEYS 순서, '/'로 이은 점수)을 붙인다. returns (표, 시장 건전성)"""
    df = df.copy()
    nan = pd.Series(np.nan, index=df.index)
    g = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else nan
    L = lambda x, a, b: ((x - a) / (b - a)).clip(0, 1)
    one = lambda c: (g(c) == 1).astype(float).where(g(c).notna())
    price = g("현재가" if key == "crypto" else "종가")
    sq = lambda c: g(c).map({2: 1., 1: .6, -2: .4, -1: 0.})  # -1 연빨강(하락 힘이 커짐)이 가장 나쁨
    low = (price / g("52주저가").where(lambda x: x > 0) - 1) * 100 if key == "kr" else g("저점대비")
    heat = [g("과열" + k) for k in "일주월"]
    hw = sum(x.notna() * w for x, w in zip(heat, (1, 2, 3)))
    roe, per = g("ROE"), g("PER")
    br = breadth(df, key)
    P = {"일봉": one("ST일"), "주봉": one("ST주"), "월봉": one("ST월"),
         "단계": g("와인스타인").map({1: .4, 2: 1., 3: .3, 4: 0.}),
         "저점대비": L(low, 0, 100), "RS": g("RS점수") / 100,
         "신고가": L(g("90일고점대비" if key == "crypto" else "52주고점대비"), -30, -2),
         "SQZMOM": (sq("SQZ색") * 2 + sq("SQZ주색") * 4 + sq("SQZ월색") * 4) / 10,
         "거래대금": L(g("돈비율"), .6, 1.6), "테마": g("테마점수") / 100,
         "파동": g("파동").map(WAVE).fillna(.3).where(g("파동").notna()),
         "목표": L(g("파동목표2") / price - 1, 0, .3).fillna(.3).where(g("파동").notna()),
         "변동성": 1 - L(g("ATR%"), *ATR[key]),
         "과열": (1 - sum(x.fillna(0) * w for x, w in zip(heat, (1, 2, 3))) / (hw * 6).where(hw > 0)) if key != "crypto" else 1 - L(g("MA200이격"), 30, 120),
         "시장": pd.Series(L(pd.Series([br]), .35, .65).iloc[0], index=df.index),
         "재무": (L(roe, 0, 20) * .6 + L(-per.where(per > 0), -40, -10).fillna(0) * .4).where(roe.notna())}
    etf = df["시장"] == "ETF" if key == "kr" else df["ETF"] == 1 if "ETF" in df else pd.Series(False, index=df.index)
    w = np.tile(np.array(W[key], float), (len(df), 1))
    for k in ("테마", "재무"):  # ETF에는 해당 없는 항목
        w[etf.to_numpy(), KEYS.index(k)] = 0
    A = np.column_stack([P[k].to_numpy(float) for k in KEYS])
    have = np.isfinite(A)
    s = (np.where(have, A, .5) * w).sum(1) / w.sum(1) * 100
    cover = (have * w).sum(1) / w.sum(1)
    df["총점"] = np.where((cover >= .7) & g("ST일").notna() & g("ST주").notna(), np.round(s), np.nan)
    f = lambda a, h, ww: "" if ww == 0 else "-" if not h else f"{a * ww:.1f}".rstrip("0").rstrip(".")
    ok = df["총점"].notna().to_numpy()
    df["총점항목"] = ["/".join(f(*x) for x in zip(A[i], have[i], w[i])) if ok[i] else None for i in range(len(df))]
    return df, br


def track(df: pd.DataFrame, old: pd.DataFrame | None, key: str, today: int) -> pd.DataFrame:
    """총점이 ENTER를 넘은 날(YYMMDD)과 그때 가격. LEAVE 아래로 내려가면 지운다. 처음부터 넘어 있던 종목은 알 수 없어 비운다"""
    p = "현재가" if key == "crypto" else "종가"
    O = {}
    if old is not None and "총점" in old:
        c = [x if x in old else None for x in ("총점진입", "총점진입가")]
        O = {str(r["티커"]): (r["총점"], *(r[x] if x else np.nan for x in c)) for _, r in old.iterrows()}
    D, V = [], []
    for t, s, v in zip(df["티커"].astype(str), df["총점"], df[p]):
        o = O.get(t)
        d, q = (o[1], o[2]) if o and pd.notna(o[1]) and s >= LEAVE else (np.nan, np.nan)
        if pd.isna(d) and o and pd.notna(o[0]) and o[0] < ENTER <= s:
            d, q = today, v
        D.append(d), V.append(q)
    df["총점진입"], df["총점진입가"] = pd.array(D, dtype=float), pd.array(V, dtype=float)
    return df
