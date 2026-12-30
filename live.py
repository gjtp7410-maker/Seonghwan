"""
실시간 시세: 앱을 새로고침할 때마다 전 종목의 현재가를 받아 수집 데이터 위에 덮어쓴다.

- 새로 받는 값: 가격, 등락률, 시총, 거래대금 (미국은 PER·PBR·배당·12개월 수익률·이평 이격도)
- 가격에 비례해 다시 계산: PER·PBR·배당률, 기간 수익률, 고점 대비, ST선까지 거리
- 그대로 두는 값: 슈퍼트렌드·SQZ·RSI·MACD 등 봉 차트가 필요한 신호 (collector.py 수집 시점 기준)
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from collector import BINANCE, _n, get

PRICE = {"kr": "종가", "us": "종가", "crypto": "현재가"}
SOURCE = {"kr": "네이버 증권", "us": "야후 파이낸스", "crypto": "바이낸스"}
UP = ("PER", "추정PER", "선행PER", "PBR")
DOWN = ("배당률",)
# (지금가/기준가 - 1) * 100 꼴의 열
REL = ("수익률1M", "수익률3M", "수익률12M", "수익률7D", "수익률30D", "수익률90D",
       "52주고점대비", "90일고점대비", "저점대비", "ST일_거리", "매도선거리", "EMA20이격", "EMA50이격",
       "MA20이격", "MA50이격", "MA60이격", "MA120이격", "MA200이격", "50일선이격", "200일선이격")


def live_kr() -> pd.DataFrame:
    base = "https://m.stock.naver.com/api/stocks/marketValue"

    def page(a):
        return get(f"{base}/{a[0]}", retries=2, timeout=8, params={"page": a[1], "pageSize": 100}).json()

    mk = ("KOSPI", "KOSDAQ")
    with ThreadPoolExecutor(max_workers=8) as ex:
        first = list(ex.map(page, [(m, 1) for m in mk]))
        rest = [(m, p) for m, j in zip(mk, first) for p in range(2, -(-int(j["totalCount"]) // 100) + 1)]
        pages = first + list(ex.map(page, rest))
    rows = [{"티커": s["itemCode"], "종가": _n(s.get("closePrice")), "등락률": _n(s.get("fluctuationsRatio")),
             "시총_억": _n(s.get("marketValue")), "거래대금_억": _n(s.get("accumulatedTradingValue")) / 100}
            for j in pages for s in j.get("stocks", [])]
    return pd.DataFrame(rows)


def live_us() -> pd.DataFrame:
    import yfinance as yf
    from yfinance import EquityQuery as Q

    q = Q("and", [Q("eq", ["region", "us"]),
                  Q("is-in", ["exchange", "NMS", "NGM", "NCM", "NYQ", "ASE", "PCX", "BTS"]),
                  Q("gte", ["intradaymarketcap", 10_000_000])])

    def page(off):
        for i in range(2):
            try:
                return yf.screen(q, offset=off, size=250, sortField="intradaymarketcap", sortAsc=False)
            except Exception:
                if i:
                    raise

    first = page(0)
    with ThreadPoolExecutor(max_workers=4) as ex:
        pages = [first] + list(ex.map(page, range(250, int(first["total"]), 250)))
    t = pd.DataFrame([x for p in pages for x in p["quotes"]])

    def col(n):
        return pd.to_numeric(t[n], errors="coerce") if n in t else pd.Series(np.nan, index=t.index)

    return pd.DataFrame({
        "티커": t["symbol"].str.replace(".", "-", regex=False),
        "종가": col("regularMarketPrice"), "등락률": col("regularMarketChangePercent"),
        "시총_백만달러": col("marketCap") / 1e6, "PER": col("trailingPE"), "선행PER": col("forwardPE"),
        "PBR": col("priceToBook"), "수익률12M": col("fiftyTwoWeekChangePercent"),
        "50일선이격": col("fiftyDayAverageChangePercent") * 100,
        "200일선이격": col("twoHundredDayAverageChangePercent") * 100,
    })


def live_crypto() -> pd.DataFrame:
    err = None
    for b in BINANCE:
        try:
            t = pd.DataFrame(get(f"{b}/api/v3/ticker/24hr", retries=1, timeout=10).json())
            break
        except Exception as e:
            err = e
    else:
        raise RuntimeError(f"바이낸스 접속 실패: {err}")
    num = lambda c: pd.to_numeric(t[c], errors="coerce")
    return pd.DataFrame({"티커": t["symbol"], "현재가": num("lastPrice"), "등락률24H": num("priceChangePercent"),
                         "거래대금_백만USDT": num("quoteVolume") / 1e6, "고가24H": num("highPrice"),
                         "저가24H": num("lowPrice"), "거래건수": num("count")})


FETCH = {"kr": live_kr, "us": live_us, "crypto": live_crypto}


def merge(key: str, base: pd.DataFrame, live: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """수집 데이터(base)에 실시간 값(live)을 덮어쓴다. returns (표, 시세가 갱신된 종목 수)"""
    p = PRICE[key]
    live = live[live[p] > 0].drop_duplicates("티커").set_index("티커")
    df = base.copy()
    new = live.reindex(df["티커"])
    old = pd.to_numeric(df[p], errors="coerce")
    old = old.where(old > 0)
    ratio = pd.Series(new[p].to_numpy(), index=df.index) / old
    # 액면분할·병합처럼 가격 단위가 바뀐 종목은 파생값을 환산하지 않는다
    # 소수 4자리로 반올림돼 저장된 초저가 코인도 환산 오차가 커서 제외한다
    coarse = (old < 0.05) & (old.round(4) == old)
    r = ratio.where(ratio.between(0.4, 2.5) & ~coarse, 1.0)
    for c in UP:
        if c in df:
            df[c] = df[c] * r
    for c in DOWN:
        if c in df:
            df[c] = df[c] / r
    for c in REL:
        if c in df:
            df[c] = ((1 + df[c] / 100) * r - 1) * 100
    for c in ("52주고점대비", "90일고점대비"):
        if c in df:
            df[c] = df[c].clip(upper=0)
    for c in new.columns:
        if c in df:
            v = pd.Series(new[c].to_numpy(), index=df.index)
            df[c] = v.where(v.notna(), df[c])
    return df, int(new[p].notna().sum())
