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


def kr_naver() -> pd.DataFrame:
    """KRX가 막혔을 때의 대체 경로: 네이버 금융 시가총액 순위 페이지."""
    from io import StringIO

    rows = []
    for sosok, mkt in ((0, "KOSPI"), (1, "KOSDAQ")):
        page = 1
        while True:
            url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
            r = get(url, headers={"User-Agent": UA["User-Agent"]})
            html = r.content.decode("euc-kr", "replace")
            codes = re.findall(r'href="/item/main\.naver\?code=(\d{6})" class="tltle">(.*?)</a>', html)
            if not codes:
                break
            t = pd.read_html(StringIO(html), match="종목명")[0].dropna(subset=["종목명"])
            t = t[t["종목명"].astype(str) != "종목명"]
            name2code = {n: c for c, n in codes}
            t["티커"] = t["종목명"].map(name2code)
            t["시장"] = mkt
            rows.append(t)
            page += 1
            time.sleep(0.3)
            if page > 60:
                break
    t = pd.concat(rows, ignore_index=True)
    df = pd.DataFrame({
        "티커": t["티커"], "종목": t["종목명"], "시장": t["시장"],
        "종가": to_num(t["현재가"]).values,
        "등락률": to_num(t["등락률"]).values,
        "시총_억": to_num(t["시가총액"]).values,
        "PER": to_num(t["PER"]).values,
        "ROE": to_num(t["ROE"]).values,
        "외국인비율": to_num(t["외국인비율"]).values,
        "거래량": to_num(t["거래량"]).values,
    })
    return df.dropna(subset=["티커"])


def kr_sector() -> pd.DataFrame | None:
    try:
        import FinanceDataReader as fdr

        d = fdr.StockListing("KRX-DESC")
        d = d.rename(columns={"Code": "티커", "Sector": "섹터", "Industry": "주요제품"})
        return d[["티커", "섹터", "주요제품"]]
    except Exception as e:
        log("  섹터 정보 실패:", e)
        return None


def kr():
    try:
        df = kr_pykrx()
        src = "KRX(pykrx)"
    except Exception as e:
        log("  pykrx 실패 → 네이버로 대체:", e)
        df = kr_naver()
        src = "네이버 금융"
    sec = kr_sector()
    if sec is not None:
        df = df.merge(sec, on="티커", how="left")
        cols = ["티커", "종목", "시장", "섹터", "주요제품"]
        df = df[cols + [c for c in df.columns if c not in cols]]
    df["티커"] = df["티커"].astype(str).str.zfill(6)
    return df.sort_values("시총_억", ascending=False), src


# =========================================================
# 미국 주식
# =========================================================
def us_nasdaq_list() -> pd.DataFrame:
    r = get("https://api.nasdaq.com/api/screener/stocks",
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

    q = EquityQuery("and", [
        EquityQuery("eq", ["region", "us"]),
        EquityQuery("gte", ["intradaymarketcap", 30_000_000]),
    ])
    out, offset, total = [], 0, None
    while total is None or offset < total:
        res = None
        for i in range(3):
            try:
                res = yf.screen(q, offset=offset, size=250, sortField="intradaymarketcap", sortAsc=False)
                break
            except Exception as e:
                log(f"  야후 스크리너 재시도 {i + 1}: {e}")
                time.sleep(5 * (i + 1))
        if not res or not res.get("quotes"):
            break
        total = res.get("total", 0)
        out += res["quotes"]
        offset += 250
        log(f"  야후 {len(out)}/{total}")
        time.sleep(1)
    q = pd.DataFrame(out)

    def col(name):
        return pd.to_numeric(q[name], errors="coerce") if name in q else pd.Series(np.nan, index=q.index)

    div = col("trailingAnnualDividendYield") * 100
    div = div.fillna(col("dividendYield"))
    eps, bv = col("epsTrailingTwelveMonths"), col("bookValue")
    return pd.DataFrame({
        "티커": q["symbol"].str.replace(".", "-", regex=False),
        "이름Y": q.get("shortName"),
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
        df = ysc.rename(columns={"이름Y": "종목", "Y종가": "종가", "Y등락률": "등락률", "Y시총": "시총_백만달러"})
        src = "야후 파이낸스"
    elif ysc is None:
        df, src = base, "Nasdaq"
    else:
        df = base.merge(ysc, on="티커", how="left")
        for a, b in (("종가", "Y종가"), ("등락률", "Y등락률"), ("시총_백만달러", "Y시총")):
            df[a] = df[a].fillna(df[b])
        df = df.drop(columns=["이름Y", "Y종가", "Y등락률", "Y시총"])
        src = "Nasdaq + 야후 파이낸스"
    return df.sort_values("시총_백만달러", ascending=False), src


# =========================================================
# 코인 (바이낸스 USDT)
# =========================================================
BINANCE = ["https://data-api.binance.vision", "https://api.binance.com", "https://api1.binance.com"]
STABLE = {"USDC", "FDUSD", "TUSD", "BUSD", "USDP", "DAI", "AEUR", "EUR", "EURI", "USDE", "XUSD", "USD1", "BFUSD", "PAXG"}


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

    def kl(sym):
        try:
            k = get(f"{base}/api/v3/klines", params={"symbol": sym, "interval": "1d", "limit": 200}).json()
            c = np.array([float(x[4]) for x in k])
            h = np.array([float(x[2]) for x in k])
            last = c[-1]
            ret = lambda n: (last / c[-1 - n] - 1) * 100 if len(c) > n else np.nan
            return {
                "티커": sym,
                "수익률7D": ret(7), "수익률30D": ret(30), "수익률90D": ret(90),
                "RSI14": rsi(c),
                "MA50이격": (last / c[-50:].mean() - 1) * 100 if len(c) >= 50 else np.nan,
                "MA200이격": (last / c[-200:].mean() - 1) * 100 if len(c) >= 200 else np.nan,
                "90일고점대비": (last / h[-90:].max() - 1) * 100,
                "상장일수": len(c) if len(c) < 200 else np.nan,
            }
        except Exception:
            return {"티커": sym}

    with ThreadPoolExecutor(max_workers=6) as ex:
        extra = pd.DataFrame(list(ex.map(kl, df["티커"])))
    log(f"  일봉 지표 {extra.dropna(subset=['RSI14']).shape[0]}/{len(df)}개")
    return df.merge(extra, on="티커", how="left")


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
            df = df.round(4)
            df.to_csv(DATA / f"{key}.csv", index=False, encoding="utf-8-sig")
            meta[key] = {"updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M"), "rows": len(df),
                         "source": src, "error": None}
            log(f"✔ {name} {len(df)}개 저장 ({src})")
            ok += 1
        except Exception as e:
            traceback.print_exc()
            meta.setdefault(key, {})["error"] = f"{datetime.now(KST):%Y-%m-%d %H:%M} {e}"
            log(f"✘ {name} 실패: {e}")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a in JOBS] or list(JOBS)
    sys.exit(main(args))
