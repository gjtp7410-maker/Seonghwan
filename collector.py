"""
데이터 수집기 — GitHub Actions가 정해진 시간마다 실행해서 data/*.csv를 갱신한다.

    python collector.py kr us crypto

국내: pykrx(KRX) → 실패하면 네이버 금융 시가총액 페이지
미국: Nasdaq 전 종목 목록 + 야후 파이낸스 스크리너(재무 지표)
코인: 바이낸스 USDT 마켓 전 종목 (+ 일봉으로 수익률·RSI 계산)
"""
import json
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from indicators import add_rs, base_rule, entry, extras, finish_entry, ichi_extras, levels, peak_steps, signals
from score import scorecard
import mine
import bnf
import model
import theory
import total

DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)
KST = timezone(timedelta(hours=9))
UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}


def log(*a):
    print(f"[{datetime.now(KST):%H:%M:%S}]", *a, flush=True)


def above_ma(close, n=120) -> float:
    """지수가 n일선 위면 1, 아래면 0"""
    s = pd.Series(close).dropna()
    return float(s.iloc[-1] > s.tail(n).mean()) if len(s) >= n else np.nan


def week_closed(mkt, last_day) -> bool:
    """마지막 일봉이 속한 주의 금요일 장이 끝났는지 (한국 시간 기준)"""
    last_day = pd.Timestamp(last_day).tz_localize(None).normalize()
    fri = last_day + pd.Timedelta(days=4 - last_day.weekday())
    end = fri + (pd.Timedelta(hours=15, minutes=45) if mkt == "kr" else pd.Timedelta(days=1, hours=6, minutes=10))
    return pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None) > end


def _end(mkt, day):
    """그 날짜 일봉이 끝나는 한국 시각"""
    day = pd.Timestamp(day).tz_localize(None).normalize()
    return day + (pd.Timedelta(hours=15, minutes=30) if mkt == "kr" else pd.Timedelta(days=1, hours=6))


def closed_flags(mkt, last_day):
    """마지막 일봉·주봉·월봉이 각각 마감됐는지. 월봉은 다음 평일이 다음 달이거나 이미 달이 바뀌었으면 마감"""
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    last_day = pd.Timestamp(last_day).tz_localize(None).normalize()
    d = now > _end(mkt, last_day) + pd.Timedelta(minutes=10)
    nxt = last_day + pd.offsets.BDay(1)
    return d, d and week_closed(mkt, last_day), d and last_day.month != min(nxt, now, key=lambda x: x.month == last_day.month).month


def stock_rule(mkt, d, w, m) -> dict:
    a, b, c = closed_flags(mkt, d.index[-1])
    out = levels(d, a)
    out.update(scorecard(d, w, m, mkt, b, c))
    try:
        out.update(total.base(d))
        out.update(theory.fields(d))
    except Exception:
        pass
    out.update(base_rule(d, w, m, ("W-SUN", "M"), a, b, c, lambda t: f"{_end(mkt, t):%y%m%d%H%M}"))
    return out


# 가격 열은 유효숫자 7자리로 남긴다 (초저가 코인이 0으로 잘리지 않게)
PRICE_COLS = ("현재가", "고가24H", "저가24H", "주간매도선", "주간기준선", "샹들리에", "ATR추적선", "PSAR", "돈치안20고", "돈치안20저",
              "돈치안10저", "전봉저가", "5봉저가", "지지선", "저항선", "앵커VWAP", "기본가",
              "파동목표1", "파동목표2", "파동무효", "신호목표1", "신호목표2", "추세가", "총점진입가")


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.select_dtypes("number"):
        if c in PRICE_COLS:
            v = df[c].to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                k = 10.0 ** (6 - np.floor(np.log10(np.abs(v))))
                df[c] = np.where(np.isfinite(k), np.round(v * k) / k, v)
        else:
            df[c] = df[c].round(4 if c in ("종가", "SQZ값", "EPS") else 3)
    return df


def get(url, retries=3, **kw):
    kw.setdefault("headers", UA)
    kw.setdefault("timeout", 30)
    for i in range(retries):
        try:
            r = requests.get(url, **kw)
            r.raise_for_status()
            return r
        except Exception as e:
            if i == retries - 1:
                raise
            log(f"  재시도 {i + 1}: {url} ({e})")
            time.sleep(2 * (i + 1))


def to_num(s):
    return pd.to_numeric(
        pd.Series(s).astype(str).str.replace(r"[,$%+\s]", "", regex=True).replace({"": None, "N/A": None, "nan": None}),
        errors="coerce",
    )


# =========================================================
# 국내 주식
# =========================================================
def kr_pykrx() -> pd.DataFrame:
    from pykrx import stock

    today = datetime.now(KST)
    d = stock.get_nearest_business_day_in_a_week(today.strftime("%Y%m%d"))
    log("  기준일", d)
    parts = []
    for mkt in ("KOSPI", "KOSDAQ"):
        o = stock.get_market_ohlcv(d, market=mkt)
        if o is None or o.empty:
            raise RuntimeError(f"{mkt} 시세가 비어 있음")
        o["시장"] = mkt
        parts.append(o)
    ohlcv = pd.concat(parts)
    cap = stock.get_market_cap(d, market="ALL")
    fund = stock.get_market_fundamental(d, market="ALL")

    df = pd.DataFrame(index=ohlcv.index)
    df["종목"] = [stock.get_market_ticker_name(t) for t in df.index]
    df["시장"] = ohlcv["시장"]
    df["종가"] = ohlcv["종가"]
    df["등락률"] = ohlcv["등락률"]
    df["시총_억"] = cap["시가총액"].reindex(df.index) / 1e8
    df["거래대금_억"] = ohlcv["거래대금"] / 1e8
    for c in ("PER", "PBR", "EPS", "BPS"):
        df[c] = fund[c].reindex(df.index).replace(0, np.nan)
    df["배당률"] = fund["DIV"].reindex(df.index)
    df["ROE"] = np.where(df["BPS"] > 0, df["EPS"] / df["BPS"] * 100, np.nan)

    # 기간 수익률 (한 번에 전 종목 종가를 받아 비교)
    for label, days in (("수익률1M", 30), ("수익률3M", 91), ("수익률12M", 365)):
        try:
            pd_ = stock.get_nearest_business_day_in_a_week((today - timedelta(days=days)).strftime("%Y%m%d"))
            past = stock.get_market_ohlcv(pd_, market="ALL")["종가"].replace(0, np.nan)
            df[label] = (df["종가"] / past.reindex(df.index) - 1) * 100
        except Exception as e:
            log(f"  {label} 실패: {e}")
    df.index.name = "티커"
    return df.reset_index()


def _n(v):
    """'5.88배', '31,809원', '3.32%', 'N/A' → float"""
    if v is None:
        return np.nan
    m = re.search(r"-?[\d,]*\.?\d+", str(v))
    return float(m.group().replace(",", "")) if m else np.nan


def fchart(code: str, tf: str, count: int) -> pd.DataFrame:
    """네이버 차트 데이터 (수정주가). tf: day/week/month"""
    r = get("https://fchart.stock.naver.com/sise.nhn", retries=2,
            params={"symbol": code, "timeframe": tf, "count": count, "requestType": 0})
    rows = [x.split("|") for x in re.findall(r'data="([^"]+)"', r.text)]
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df[(df["close"] > 0) & (df["high"] > 0) & (df["low"] > 0)]
    return df.reset_index(drop=True)


def kr_naver() -> pd.DataFrame:
    """네이버 증권 모바일 API: 전 종목 목록 → 종목별 지표 → 일봉으로 수익률·RSI."""
    base = "https://m.stock.naver.com/api"
    items = []
    for mkt in ("KOSPI", "KOSDAQ"):
        page = 1
        while True:
            j = get(f"{base}/stocks/marketValue/{mkt}", params={"page": page, "pageSize": 100}).json()
            st_ = j.get("stocks") or []
            for s in st_:
                kind = s.get("stockEndType")
                if kind not in ("stock", "etf"):
                    continue  # ETN 제외
                items.append({
                    "티커": s["itemCode"], "종목": s["stockName"], "시장": mkt if kind == "stock" else "ETF",
                    "종가": _n(s.get("closePrice")),
                    "등락률": _n(s.get("fluctuationsRatio")),
                    "시총_억": _n(s.get("marketValue")),
                    "거래대금_억": _n(s.get("accumulatedTradingValue")) / 100,  # 백만원 → 억
                })
            if len(st_) < 100 or page * 100 >= (j.get("totalCount") or 0):
                break
            page += 1
            time.sleep(0.15)
    df = pd.DataFrame(items).drop_duplicates("티커")
    # ETF는 거래가 활발한 것만: 거래대금 10억 이상, 많은 순 200개
    cash = df["종목"].str.contains("머니마켓|CD금리|CD1년|KOFR|SOFR|단기채|단기통안|통안채|금리액티브|파킹|초단기|만기매칭")  # 현금성 ETF는 추세 매매 대상이 아님
    etf = df[(df["시장"] == "ETF") & (df["거래대금_억"] >= 10) & ~cash].nlargest(200, "거래대금_억").index
    log(f"  ETF {(df['시장'] == 'ETF').sum()}개 중 {len(etf)}개 사용")
    df = df[(df["시장"] != "ETF") | df.index.isin(etf)]
    log(f"  네이버 목록 {len(df)}개")

    def detail(code):
        out = {"티커": code}
        try:
            j = get(f"{base}/stock/{code}/integration", retries=2).json()
            info = {t.get("code"): t.get("value") for t in j.get("totalInfos", [])}
            out.update({
                "PER": _n(info.get("per")), "추정PER": _n(info.get("cnsPer")),
                "PBR": _n(info.get("pbr")), "EPS": _n(info.get("eps")), "BPS": _n(info.get("bps")),
                "배당률": _n(info.get("dividendYieldRatio")),
                "외인소진율": _n(info.get("foreignRate")),
                "52주고가": _n(info.get("highPriceOf52Weeks")),
                "52주저가": _n(info.get("lowPriceOf52Weeks")),
                "업종코드": j.get("industryCode"),
            })
        except Exception:
            pass
        try:  # 일·주·월봉 (fchart)
            d = fchart(code, "day", 500)
            c = d["close"].to_numpy()
            if len(c) > 20:
                last = c[-1]
                ret = lambda n: (last / c[-1 - n] - 1) * 100 if len(c) > n else np.nan
                if len(c) > 60:  # 테마 점수 재료. 저장하기 전에 지운다
                    va = c * d["volume"].to_numpy(float)
                    out.update({"_r5": last / c[-6] - 1, "_r20": last / c[-21] - 1, "_v5": va[-5:].mean(), "_v60": va[-60:].mean()})
                out["_1년고"], out["_1년저"] = year_range(d)
                out.update({
                    "수익률1M": ret(21), "수익률3M": ret(63), "수익률12M": ret(250),
                    "RSI14": rsi(c),
                    "_종가": last, "MA20이격": (last / c[-20:].mean() - 1) * 100,
                    "MA60이격": (last / c[-60:].mean() - 1) * 100 if len(c) >= 60 else np.nan,
                    "MA120이격": (last / c[-120:].mean() - 1) * 100 if len(c) >= 120 else np.nan,
                })
                try:
                    out.update(extras(d))
                except Exception:
                    pass
                w, m = fchart(code, "week", 301), fchart(code, "month", 120)
                d, w, m = (x.set_index(pd.to_datetime(x["date"].astype(int).astype(str))) for x in (d, w, m))
                w_, w = w, w.tail(200)  # 보조 신호의 레인지필터만 시험과 같은 길이를 쓴다
                wc = week_closed("kr", d.index[-1])
                out.update(signals(d, w, m, wc))
                out["_고점"], out["_차트"] = peak_steps(d), chart_code(d)
                out.update(ichi_extras(d, w, wc))
                out.update(mine.base(d, w, out.get("ST주"), out.get("ST주_경과")))
                out["보조"] = mine.aux(d, w_, m, out.get("ST주"), out.get("SQZ월색"))
                try:
                    out["_bnf"] = bnf.state(d)
                except Exception:
                    pass
                out.update(entry(d, w, m))
                out.update(stock_rule("kr", d, w, m))
        except Exception:
            pass
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        extra = pd.DataFrame(list(ex.map(detail, df["티커"])))
    log(f"  지표 {extra['PER'].notna().sum() if 'PER' in extra else 0}개, "
        f"일봉 {extra['RSI14'].notna().sum() if 'RSI14' in extra else 0}개")
    df = df.merge(extra, on="티커", how="left")
    for c in ("PER", "추정PER", "PBR"):
        if c in df:
            df.loc[df[c] <= 0, c] = np.nan
    if {"EPS", "BPS"} <= set(df.columns):
        df["ROE"] = np.where(df["BPS"] > 0, df["EPS"] / df["BPS"] * 100, np.nan)
    df = fix_range(df)
    if "52주고가" in df:
        df["52주고점대비"] = (df["종가"] / df["52주고가"] - 1) * 100
    return df


def year_range(d) -> tuple:
    """수정주가 일봉으로 센 1년 최고가·최저가. 거래가 멈춘 날은 고가·저가가 0으로 와서 뺀다"""
    day = pd.to_datetime(d["date"].astype(int).astype(str))
    x = d[day > day.iloc[-1] - pd.DateOffset(years=1)]
    h, l = x["high"].to_numpy(float), x["low"].to_numpy(float)
    ok = (h > 0) & (l > 0)
    return (h[ok].max(), l[ok].min()) if ok.any() else (np.nan, np.nan)


def fix_range(df, gap=1.15):
    """네이버의 52주 최고·최저가는 무상증자·액면분할·감자 전 가격이 그대로 남아 있을 때가 있다.
    수정주가 일봉과 15% 넘게 다를 때만 일봉 쪽을 쓴다. 그보다 작은 차이는 배당락이나 집계 기준 차이라 그대로 둔다"""
    if "_1년고" not in df or "52주고가" not in df:
        return df.drop(columns=["_1년고", "_1년저"], errors="ignore")
    log_ = []
    for c, k in (("52주고가", "_1년고"), ("52주저가", "_1년저")):
        q = df[c] / df[k]
        bad = (q > gap) | ((q > 0) & (q < 1 / gap))
        for _, r in df[bad].iterrows():
            log_.append([str(r["티커"]), r["종목"], c, None if pd.isna(r[c]) else float(r[c]), float(r[k])])
        df.loc[bad, c] = df.loc[bad, k]
    log(f"  52주 최고·최저가 {len(log_)}개를 수정주가로 바꿈 ({len({x[0] for x in log_})}종목)")
    for x in log_:
        log("   바꿈", *x)
    return df.drop(columns=["_1년고", "_1년저"])


def fill_sector(df):
    """업종을 못 받은 종목은 저장해 둔 목록(sector_kr.json)으로 채운다"""
    try:
        old = json.loads((Path(__file__).parent / "sector_kr.json").read_text(encoding="utf-8"))
        now = df["업종"].astype(object) if "업종" in df else pd.Series(None, index=df.index, dtype=object)
        df["업종"] = now.where(now.notna(), df["티커"].astype(str).map(old))
    except Exception as e:
        log("  업종 채우기 실패:", e)
    return df


def kr_sector() -> pd.DataFrame | None:
    try:
        import FinanceDataReader as fdr

        d = fdr.StockListing("KRX-DESC")
        d = d.rename(columns={"Code": "티커", "Industry": "업종"})
        return d[["티커", "업종"]]
    except Exception as e:
        log("  섹터 정보 실패:", e)
        return None


NTH = []  # 세부 테마 순위 (themes.stock_scores)


def kr():
    import os

    df = None
    if os.environ.get("KRX_ID"):  # KRX 계정이 등록돼 있을 때만 pykrx 사용
        try:
            df, src = kr_pykrx(), "KRX(pykrx)"
        except Exception as e:
            log("  pykrx 실패 → 네이버로 대체:", e)
    if df is None:
        df, src = kr_naver(), "네이버 증권"
    sec = kr_sector()
    if sec is not None:
        df = df.merge(sec, on="티커", how="left")
        cols = ["티커", "종목", "시장", "업종"]
        df = df[cols + [c for c in df.columns if c not in cols]]
    df["티커"] = df["티커"].astype(str).str.zfill(6)
    df = fill_sector(df)
    log(f"  업종 {df['업종'].notna().sum()}개")
    if "업종코드" in df:
        df["업종코드"] = df["업종코드"].astype("string")
    df = add_rs(df)
    up = {}
    for k in ("KOSPI", "KOSDAQ"):
        try:
            up[k] = above_ma(fchart(k, "day", 200)["close"])
        except Exception as e:
            log(f"  {k} 지수 실패: {e}")
    mk = df["시장"].map(up)
    if "MA120이격" in df:  # ETF는 지수 대신 그 ETF 가격이 120일선 위인지로 본다
        e = df["시장"] == "ETF"
        mk = mk.astype(float).mask(e, (df["MA120이격"] > 0).astype(float).where(df["MA120이격"].notna()))
        if "업종" in df:
            df["업종"] = df["업종"].astype(object).mask(e, "ETF")
    df = finish_entry(df, mk)
    try:
        import themes
        df, NTH[:] = themes.stock_scores(df, DATA / "theme_map.json")
        log(f"  테마 점수 {df['테마점수'].notna().sum()}개, 강한 테마 {[x[:2] for x in NTH[:5]]}")
    except Exception as e:
        log("  테마 점수 실패:", repr(e)[:200])
    df = df.drop(columns=["_r5", "_r20", "_v5", "_v60"], errors="ignore")
    return df.sort_values("시총_억", ascending=False), src


# =========================================================
# 미국 주식
# =========================================================
def us_nasdaq_list() -> pd.DataFrame:
    r = get("https://api.nasdaq.com/api/screener/stocks", retries=1, timeout=15,
            params={"tableonly": "true", "download": "true", "limit": "10000"})
    rows = r.json()["data"]["rows"]
    t = pd.DataFrame(rows)
    df = pd.DataFrame({
        "티커": t["symbol"].str.strip().str.replace(r"[/^]", "-", regex=True),
        "종목": t["name"],
        "섹터": t.get("sector"),
        "업종": t.get("industry"),
        "국가": t.get("country"),
        "종가": to_num(t["lastsale"]).values,
        "등락률": to_num(t["pctchange"]).values,
        "시총_백만달러": (to_num(t["marketCap"]) / 1e6).values,
        "거래량": to_num(t["volume"]).values,
    })
    return df


def us_yahoo_screen() -> pd.DataFrame:
    import yfinance as yf
    from yfinance import EquityQuery

    # 장외(OTC) 제외: 뉴욕증권거래소·나스닥·아멕스 등 정규 거래소만
    EXCH = ["NMS", "NGM", "NCM", "NYQ", "ASE", "PCX", "BTS"]
    SECTORS = ["Technology", "Healthcare", "Financial Services", "Consumer Cyclical", "Industrials",
               "Communication Services", "Consumer Defensive", "Energy", "Basic Materials",
               "Real Estate", "Utilities"]
    KO = {"Technology": "기술", "Healthcare": "헬스케어", "Financial Services": "금융",
          "Consumer Cyclical": "경기소비재", "Industrials": "산업재", "Communication Services": "커뮤니케이션",
          "Consumer Defensive": "필수소비재", "Energy": "에너지", "Basic Materials": "소재",
          "Real Estate": "부동산", "Utilities": "유틸리티"}

    def run(conds, sector=None):
        q = EquityQuery("and", conds)
        out, offset, total = [], 0, None
        while total is None or offset < total:
            res = None
            for i in range(3):
                try:
                    res = yf.screen(q, offset=offset, size=250, sortField="intradaymarketcap", sortAsc=False)
                    break
                except Exception as e:
                    log(f"  야후 재시도 {i + 1}: {e}")
                    time.sleep(5 * (i + 1))
            if not res or not res.get("quotes"):
                break
            total = res.get("total", 0)
            for x in res["quotes"]:
                x["_sector"] = sector
            out += res["quotes"]
            offset += 250
            time.sleep(0.8)
        return out

    base = [EquityQuery("eq", ["region", "us"]), EquityQuery("is-in", ["exchange", *EXCH]),
            EquityQuery("gte", ["intradaymarketcap", 10_000_000])]
    out = []
    for s in SECTORS:
        try:
            got = run(base + [EquityQuery("eq", ["sector", s])], KO[s])
            log(f"  야후 {KO[s]} {len(got)}개")
            out += got
        except Exception as e:
            log(f"  야후 {s} 실패: {e}")
    if len(out) < 1000:  # 섹터 조회가 안 되면 섹터 없이 한 번에
        log("  섹터별 조회 부족 → 전체 조회")
        out = run(base)
    q = pd.DataFrame(out).drop_duplicates("symbol")

    def col(name):
        return pd.to_numeric(q[name], errors="coerce") if name in q else pd.Series(np.nan, index=q.index)

    div = col("trailingAnnualDividendYield") * 100
    div = div.fillna(col("dividendYield"))
    eps, bv = col("epsTrailingTwelveMonths"), col("bookValue")
    return pd.DataFrame({
        "티커": q["symbol"].str.replace(".", "-", regex=False),
        "이름Y": (q["longName"].fillna(q["shortName"]) if "longName" in q else q["shortName"]),
        "섹터Y": q["_sector"],
        "거래소": q.get("fullExchangeName"),
        "PER": col("trailingPE"),
        "선행PER": col("forwardPE"),
        "PBR": col("priceToBook"),
        "EPS": eps,
        "ROE": np.where(bv > 0, eps / bv * 100, np.nan),
        "배당률": div,
        "수익률12M": col("fiftyTwoWeekChangePercent"),
        "50일선이격": col("fiftyDayAverageChangePercent") * 100,
        "200일선이격": col("twoHundredDayAverageChangePercent") * 100,
        "Y종가": col("regularMarketPrice"),
        "Y등락률": col("regularMarketChangePercent"),
        "Y시총": col("marketCap") / 1e6,
    })


def us_signals(tickers) -> pd.DataFrame:
    """야후에서 일·주·월봉을 묶음으로 받아 슈퍼트렌드·SQZ 신호 계산"""
    import yfinance as yf

    tickers = list(dict.fromkeys(tickers))
    frames = {"1d": {}, "1wk": {}, "1mo": {}}
    periods = {"1d": "2y", "1wk": "5y", "1mo": "10y"}
    CH = 200
    for iv in frames:
        for i in range(0, len(tickers), CH):
            chunk = tickers[i:i + CH]
            for attempt in range(3):
                try:
                    data = yf.download(chunk + (["SPY"] if len(chunk) == 1 else []), period=periods[iv], interval=iv,
                                       group_by="ticker", auto_adjust=True, threads=True, progress=False)
                    for t in chunk:
                        if t in data.columns.get_level_values(0):
                            x = data[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["High", "Low", "Close"])
                            if len(x):
                                frames[iv][t] = x.rename(columns=str.lower)
                    break
                except Exception as e:
                    log(f"  야후 {iv} 묶음 {i} 재시도 {attempt + 1}: {e}")
                    time.sleep(10 * (attempt + 1))
            time.sleep(1.5)
        log(f"  야후 {iv} {len(frames[iv])}/{len(tickers)}개")
    rows = []
    for t in tickers:
        d = frames["1d"].get(t)
        if d is None or len(d) < 30:
            continue
        row = {"티커": t}
        try:  # 국내와 같은 기본 지표
            c, h = d["close"].to_numpy(float), d["high"].to_numpy(float)
            last = c[-1]
            ret = lambda n: (last / c[-1 - n] - 1) * 100 if len(c) > n else np.nan
            row.update({
                "수익률1M": ret(21), "수익률3M": ret(63), "RSI14": rsi(c),
                "MA20이격": (last / c[-20:].mean() - 1) * 100,
                "52주고점대비": (last / h[-252:].max() - 1) * 100,
            })
            row.update(extras(d))
        except Exception:
            pass
        try:
            w, m, wc = frames["1wk"].get(t), frames["1mo"].get(t), week_closed("us", d.index[-1])
            row.update(signals(d, w, m, wc))
            row["_고점"], row["_차트"] = peak_steps(d), chart_code(d)
            row.update(ichi_extras(d, w, wc))
            row.update(entry(d, w, m))
            row.update(stock_rule("us", d, w, m))
        except Exception:
            pass
        try:
            row["_종가"] = last
            row["MA120이격"] = (last / c[-120:].mean() - 1) * 100 if len(c) >= 120 else np.nan
            row.update(model.raw(d, frames["1wk"].get(t), "us"))
        except Exception:
            pass
        if len(row) > 1:
            rows.append(row)
    return pd.DataFrame(rows)


def us():
    base, ysc = None, None
    try:
        base = us_nasdaq_list()
        log(f"  Nasdaq 목록 {len(base)}개")
    except Exception as e:
        log("  Nasdaq 목록 실패:", e)
    try:
        ysc = us_yahoo_screen()
        log(f"  야후 지표 {len(ysc)}개")
    except Exception as e:
        log("  야후 스크리너 실패:", e)
    if base is None and ysc is None:
        raise RuntimeError("미국 데이터 소스가 모두 실패")
    if base is None:
        df = ysc.rename(columns={"이름Y": "종목", "섹터Y": "섹터", "Y종가": "종가", "Y등락률": "등락률",
                                 "Y시총": "시총_백만달러"})
        cols = ["티커", "종목", "섹터", "거래소", "종가", "등락률", "시총_백만달러"]
        df = df[cols + [c for c in df.columns if c not in cols]]
        src = "야후 파이낸스"
    elif ysc is None:
        df, src = base, "Nasdaq"
    else:
        df = base.merge(ysc, on="티커", how="left")
        for a, b in (("종가", "Y종가"), ("등락률", "Y등락률"), ("시총_백만달러", "Y시총")):
            df[a] = df[a].fillna(df[b])
        df = df.drop(columns=["이름Y", "섹터Y", "Y종가", "Y등락률", "Y시총"])
        src = "Nasdaq + 야후 파이낸스"
    try:
        sig = us_signals(df["티커"].tolist())
        log(f"  신호 {len(sig)}개")
        if len(sig):
            df = df.merge(sig, on="티커", how="left")
    except Exception as e:
        log("  미국 신호 실패:", e)
    df = add_rs(df)
    try:
        import yfinance as yf

        up = above_ma(yf.Ticker("SPY").history(period="1y")["Close"])
    except Exception as e:
        log("  SPY 실패:", e)
        up = np.nan
    df = finish_entry(df, up)
    return df.sort_values("시총_백만달러", ascending=False), src


# =========================================================
# 코인 (바이낸스 USDT)
# =========================================================
BINANCE = ["https://data-api.binance.vision", "https://api.binance.com", "https://api1.binance.com"]
STABLE = {"USDC", "FDUSD", "TUSD", "BUSD", "USDP", "DAI", "AEUR", "EUR", "EURI", "USDE", "XUSD", "USD1", "BFUSD", "PAXG", "USDS", "RLUSD", "PYUSD", "USDD", "GUSD"}


def rsi(close: np.ndarray, n=14) -> float:
    if len(close) <= n:
        return np.nan
    d = np.diff(close)
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = up[:n].mean(), dn[:n].mean()
    for u, v in zip(up[n:], dn[n:]):
        au, ad = (au * (n - 1) + u) / n, (ad * (n - 1) + v) / n
    return 100.0 if ad == 0 else 100 - 100 / (1 + au / ad)


def crypto_binance() -> pd.DataFrame:
    err = None
    for base in BINANCE:
        try:
            info = get(f"{base}/api/v3/exchangeInfo", params={"permissions": "SPOT"}).json()
            tick = get(f"{base}/api/v3/ticker/24hr").json()
            break
        except Exception as e:
            err = e
            log(f"  {base} 실패: {e}")
    else:
        raise RuntimeError(f"바이낸스 접속 실패: {err}")

    live = {s["symbol"]: s["baseAsset"] for s in info["symbols"]
            if s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING" and s["baseAsset"] not in STABLE}
    t = pd.DataFrame([x for x in tick if x["symbol"] in live])
    num = lambda c: pd.to_numeric(t[c], errors="coerce")
    df = pd.DataFrame({
        "티커": t["symbol"],
        "코인": t["symbol"].map(live),
        "현재가": num("lastPrice"),
        "등락률24H": num("priceChangePercent"),
        "거래대금_백만USDT": num("quoteVolume") / 1e6,
        "고가24H": num("highPrice"),
        "저가24H": num("lowPrice"),
        "거래건수": num("count"),
    })

    def klines(sym, interval, limit):
        k = get(f"{base}/api/v3/klines", params={"symbol": sym, "interval": interval, "limit": limit}).json()
        return pd.DataFrame({"open": [float(x[1]) for x in k], "high": [float(x[2]) for x in k], "low": [float(x[3]) for x in k],
                             "close": [float(x[4]) for x in k],
                             "volume": [float(x[7]) for x in k]},  # USDT 거래대금
                            index=pd.to_datetime([x[0] for x in k], unit="ms"))

    def kl(sym):
        try:
            d = klines(sym, "1d", 500)
            c, h = d["close"].to_numpy(), d["high"].to_numpy()
            last = c[-1]
            ret = lambda n: (last / c[-1 - n] - 1) * 100 if len(c) > n else np.nan
            out = {
                "티커": sym,
                "수익률7D": ret(7), "수익률30D": ret(30), "수익률90D": ret(90),
                "RSI14": rsi(c),
                "MA50이격": (last / c[-50:].mean() - 1) * 100 if len(c) >= 50 else np.nan,
                "MA200이격": (last / c[-200:].mean() - 1) * 100 if len(c) >= 200 else np.nan,
                "90일고점대비": (last / h[-90:].max() - 1) * 100,
                "상장일수": len(c) if len(c) < 500 else np.nan,
            }
            try:  # 오늘 봉은 진행 중 → 거래량비율은 24시간 거래대금으로
                out.update(extras(d, rs_bars=(30, 90, 180, 365), vol_now=vol24.get(sym)))
            except Exception:
                pass
            try:
                w, m = klines(sym, "1w", 200), klines(sym, "1M", 120)
                out.update(signals(d, w, m))
                out["_고점"], out["_차트"] = peak_steps(d), chart_code(d)
                out.update(ichi_extras(d, w))
                out.update(entry(d, w, m))
                out.update(levels(d, False))
                out.update(scorecard(d, w, m, "crypto"))
                out.update(total.base(d, 365))
                out.update(theory.fields(d, 365))
                out["_종가"] = last
                out["MA60이격"] = (last / c[-60:].mean() - 1) * 100 if len(c) >= 60 else np.nan
                out.update(model.raw(d, w, "crypto"))
            except Exception:
                out.update(signals(d))
            try:  # 1시간·4시간·일봉 규칙 (마지막 봉은 항상 진행 중)
                h1, h4 = klines(sym, "1h", 300), klines(sym, "4h", 200)
                out.update(base_rule(h1, h4, d, ("4h", "D"), False, False, False,
                                     lambda t: f"{t + pd.Timedelta(hours=10):%y%m%d%H%M}"))
                s1, s4 = signals(h1), signals(h4)
                out.update({"ST1시간": s1.get("ST일"), "ST4시간": s4.get("ST일"), "SQZ1시간색": s1.get("SQZ색")})
            except Exception:
                pass
            return out
        except Exception:
            return {"티커": sym}

    vol24 = dict(zip(df["티커"], df["거래대금_백만USDT"] * 1e6))
    with ThreadPoolExecutor(max_workers=6) as ex:
        extra = pd.DataFrame(list(ex.map(kl, df["티커"])))
    log(f"  일봉 지표 {extra.dropna(subset=['RSI14']).shape[0]}/{len(df)}개")
    # 달러 가격을 따라가는 코인 제외: 이름이 아니라 가격과 변동폭으로 거른다
    if "ATR%" in extra:
        a = df["티커"].map(extra.set_index("티커")["ATR%"])
        peg = df["현재가"].between(0.97, 1.03) & (a < 0.4)
        log("  달러 연동으로 제외:", ", ".join(df.loc[peg, "코인"]) or "없음")
        df = df[~peg]
    try:  # 업비트 원화마켓에 있는 코인 표시
        krw = {x["market"][4:] for x in get("https://api.upbit.com/v1/market/all", retries=2, timeout=10).json() if x["market"].startswith("KRW-")}
        df["업비트"] = df["코인"].isin(krw).astype(int)
        log(f"  업비트 원화마켓 {df['업비트'].sum()}개")
    except Exception as e:
        log("  업비트 목록 실패:", e)
    try:
        up = above_ma(klines("BTCUSDT", "1d", 200)["close"])
    except Exception:
        up = np.nan
    return finish_entry(add_rs(df.merge(extra, on="티커", how="left")), up)


def crypto_okx() -> pd.DataFrame:
    r = get("https://www.okx.com/api/v5/market/tickers", params={"instType": "SPOT"}).json()["data"]
    t = pd.DataFrame([x for x in r if x["instId"].endswith("-USDT")])
    last, op = pd.to_numeric(t["last"], errors="coerce"), pd.to_numeric(t["open24h"], errors="coerce")
    df = pd.DataFrame({
        "티커": t["instId"].str.replace("-", ""),
        "코인": t["instId"].str.replace("-USDT", ""),
        "현재가": last,
        "등락률24H": (last / op - 1) * 100,
        "거래대금_백만USDT": pd.to_numeric(t["volCcy24h"], errors="coerce") / 1e6,
        "고가24H": pd.to_numeric(t["high24h"], errors="coerce"),
        "저가24H": pd.to_numeric(t["low24h"], errors="coerce"),
    })
    return df[~df["코인"].isin(STABLE)]


def crypto():
    try:
        df, src = crypto_binance(), "바이낸스"
    except Exception as e:
        log("  바이낸스 실패 → OKX로 대체:", e)
        df, src = crypto_okx(), "OKX"
    return df.sort_values("거래대금_백만USDT", ascending=False), src


# =========================================================
JOBS = {"kr": ("국내주식", kr), "us": ("미국주식", us), "crypto": ("코인", crypto)}


def found_at(df, key):
    """기본 규칙이 최근 확정된 종목에 '이 스캐너가 처음 찾은 시각'(YYMMDDHHMM)을 붙인다. 같은 신호면 예전 시각을 이어 쓴다"""
    if "기본경과" not in df:
        return df
    now, old = float(f"{datetime.now(KST):%y%m%d%H%M}"), {}
    try:
        j = json.loads((DATA / f"{key}.json").read_text(encoding="utf-8"))
        p = pd.DataFrame(j["data"], columns=j["columns"])
        old = {(str(t), s): f for t, s, f in zip(p["티커"], p["기본시각"], p["기본발견"]) if pd.notna(f)}
        first = "기본발견" not in p
    except Exception:
        first = True  # 기록이 없던 때는 발견 시각을 알 수 없으므로 비워 둔다
    new = (df["기본경과"] <= (24 if key == "crypto" else 5))
    df["기본발견"] = [old.get((str(t), s), now if not first and k == 0 else np.nan) if n else np.nan
                   for t, s, k, n in zip(df["티커"], df["기본시각"], df["기본경과"], new)]
    return df


def chart_code(d, n=120):
    """카드의 작은 차트: '마지막 날짜(yymmdd),최저,최고,값들'. 값은 종가를 최저~최고 사이 0~1295로 바꿔 두 글자(36진수)로 적는다"""
    try:
        s = d["close"].dropna().tail(n)
        if len(s) < 20:
            return None
        c, lo, hi = s.to_numpy(float), float(s.min()), float(s.max())
        D = "0123456789abcdefghijklmnopqrstuvwxyz"
        v = np.rint((c - lo) / ((hi - lo) or 1) * 1295).astype(int)
        t = d["date"].iloc[-1] if "date" in getattr(d, "columns", []) else s.index[-1]
        t = f"{pd.Timestamp(str(int(t))) if isinstance(t, (int, np.integer, float)) else pd.Timestamp(t):%y%m%d}"
        return f"{t},{lo:.6g},{hi:.6g}," + "".join(D[x // 36] + D[x % 36] for x in v)
    except Exception:
        return None


def main(targets):
    meta_path = DATA / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        meta = {}
    ok = 0
    for key in targets:
        name, fn = JOBS[key]
        log(f"▶ {name} 수집 시작")
        try:
            df, src = fn()
            if "_고점" in df:  # 산 날짜 이후 최고 종가용 기록은 따로 저장 (카드의 보유 탭에서만 읽음)
                pk = df.dropna(subset=["_고점"]).set_index("티커")["_고점"].to_dict()
                if "_차트" in df:  # 카드의 작은 차트. 미국은 파일이 커져서 시총 10억 달러 이상만
                    x = df.dropna(subset=["_차트"])
                    if key == "us":
                        x = x[pd.to_numeric(x["시총_백만달러"], errors="coerce") >= 1000]
                    pk["_c"] = x.set_index("티커")["_차트"].to_dict()
                    df = df.drop(columns="_차트")
                (DATA / f"peaks_{key}.json").write_text(json.dumps(pk, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                df = df.drop(columns="_고점")
            df = found_at(df, key)
            if "_종가" in df:  # 시세 목록과 일봉을 받은 때가 달라 가격이 다르면, 이동평균선 자리가 맞도록 이격을 고친다
                k = pd.to_numeric(df["현재가" if key == "crypto" else "종가"], errors="coerce") / df["_종가"]
                for c in ("MA60이격", "MA120이격"):
                    if c in df:
                        df[c] = ((1 + df[c] / 100) * k.where(k.between(.5, 2), 1.) - 1) * 100
                df = df.drop(columns="_종가")
            try:  # 종합 점수와, 총점이 80을 넘은 날 기록
                try:
                    j = json.loads((DATA / f"{key}.json").read_text(encoding="utf-8"))
                    old = pd.DataFrame(j["data"], columns=j["columns"])
                except Exception:
                    old = None
                df, br = total.add(df, key)
                df = total.track(df, old, key, int(f"{datetime.now(KST):%y%m%d}"))
                log(f"  총점 {df['총점'].notna().sum()}개, 80 이상 {(df['총점'] >= 80).sum()}개, 시장 건전성 {br:.0%}")
            except Exception as e:
                log("  총점 실패:", repr(e)[:200])
            if key == "kr":  # 내 매매 조건과 그 뒤 성적 기록
                try:
                    p = DATA / "theme_map.json"
                    df["운"] = mine.luck(df, json.loads(p.read_text(encoding="utf-8")) if p.exists() else [])
                    try:  # 업종 분류와 상장 목록의 변화를 날짜로 남긴다
                        import history
                        meta["hist"] = history.update(df, DATA / "hist.json")
                        log(f"  분류 기록: {meta['hist']}")
                    except Exception as e:
                        log("  분류 기록 실패:", repr(e)[:200])
                    df = mine.add(df, meta.get("risk"))
                    L = mine.update(df, DATA / "mine.json")
                    meta["mine"] = {"from": L.get("from"), "log": L["log"][-80:], "all": len(L["log"])}
                    mk = mine.market(df, meta.get("risk"))
                    df = mine.add4(df, mk)
                    L4 = mine.update4(df, DATA / "mine4.json")
                    meta.pop("mine3", None)
                    meta["mine4"] = {"from": L4.get("from"), "mk": mk, "log": L4["log"][-200:]}
                    log(f"  최종 모델: 모두 충족 {df['최종조건'].map(mine.met4).sum()}개, 기록 {len(L4['log'])}개, 시장 {mk}")
                    try:
                        L5 = mine.update5(df, DATA / "mine5.json")
                        meta["mine5"] = {"from": L5.get("from"), "on": L5.get("on"), "log": L5["log"][-200:]}
                        log(f"  보조 신호: 모두 충족 {len(L5.get('on') or [])}개, 기록 {len(L5['log'])}개")
                        L6 = mine.update6(df, DATA / "mine6.json")
                        meta["mine6"] = {"from": L6.get("from"), "on": L6.get("on"), "log": L6["log"][-200:]}
                        log(f"  보조 모델 2: 모두 충족 {len(L6.get('on') or [])}개, 기록 {len(L6['log'])}개")
                        import forward  # 고정한 세 모델의 2027년 실제 성적
                        ix = fchart("KOSPI", "day", 5)
                        td = int(str(int(ix["date"].iloc[-1]))[2:])
                        if L4.get("day") == td == L6.get("day"):  # 장이 끝난 뒤의 기록일 때만
                            meta["fwd"] = forward.brief(forward.update({"mine4": L4["log"], "mine5": L5["log"], "mine6": L6["log"]}, DATA / "forward.json", td, float(ix["close"].iloc[-1])))
                            log(f"  2027년 성적판: {len(meta['fwd']['days'])}일")
                    except Exception as e:
                        log("  보조 신호 실패:", repr(e)[:200])
                    try:
                        df = bnf.add(df, meta.get("risk"))
                        L7 = bnf.update(df, DATA / "mine7.json")
                        meta["mine7"] = bnf.brief(L7)
                        b = df["BNF"].dropna()
                        log(f"  BNF매매: 상태 {len(b)}개, 이격도·RSI 맞음 {b.str.contains(r'[|]11').sum()}개, 신호 {L7['on']}, 기록 {len(L7['log'])}개, 실제 성적 {len(L7['fw']['days'])}일")
                    except Exception as e:
                        log("  BNF매매 실패:", repr(e)[:300])
                        df = df.drop(columns="_bnf", errors="ignore")
                    log(f"  내 조건: 모두 충족 {(df['내조건'].fillna('0').str.count('1') == len(mine.KEYS)).sum()}개, 기록 {len(L['log'])}개")
                except Exception as e:
                    log("  내 조건 실패:", repr(e)[:300])
                    meta["mine4"] = {**(meta.get("mine4") or {}), "err": repr(e)[:100]}  # alarm.py가 실패를 알 수 있게
            if key in model.M:  # 미국·코인 최종 모델과 그 기록
                try:
                    df, meta.setdefault("model", {})[key] = model.update(df, key, DATA / f"model_{key}.json", meta.get("risk"))
                    log(f"  최종 모델: 모두 충족 {df['최종조건'].map(model.met).sum()}개, 시장 {meta['model'][key]['mk']}, 기록일 {meta['model'][key]['day']}")
                except Exception as e:
                    traceback.print_exc()
                    meta.setdefault("model", {})[key] = {**(meta.get("model", {}).get(key) or {}), "err": repr(e)[:100]}
            df = tidy(df)
            df.to_csv(DATA / f"{key}.csv", index=False, encoding="utf-8-sig")
            df.to_json(DATA / f"{key}.json", orient="split", index=False, force_ascii=False)
            meta[key] = {"updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M"), "rows": len(df),
                         "source": src, "error": None}
            log(f"✔ {name} {len(df)}개 저장 ({src})")
            ok += 1
        except Exception as e:
            traceback.print_exc()
            meta.setdefault(key, {})["error"] = f"{datetime.now(KST):%Y-%m-%d %H:%M} {e}"
            log(f"✘ {name} 실패: {e}")
    if "kr" in targets:
        try:
            import themes
            if NTH:
                meta["nth"] = {"at": f"{datetime.now(KST):%m-%d %H:%M}", "n": len(NTH), "list": NTH[:15]}
            meta["themes"] = themes.build()
        except Exception as e:
            log("테마 순위 실패:", e)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a in JOBS] or list(JOBS)
    sys.exit(main(args))
