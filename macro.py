"""홈 화면 자료: 환율·선물·금리·원자재 카드, 투자자별 매매, 공포·탐욕. (약 10초)

항목마다 따로 받고, 못 받은 것은 빼고 돌려준다. 지어내거나 옛값을 새 값처럼 넣지 않는다.
- 카드: {"k": 묶음, "n": 이름, "v": 지금 값, "d": 전날과의 차이, "p": 등락률(%), "c": 최근 30거래일 종가, "t": 마지막 봉 날짜, "g": 소수 자리, "u": 단위}
- 금리는 등락률 대신 차이(%p)를 쓴다 (p 없음)
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd

KST = timezone(timedelta(hours=9))
# (묶음, 이름, 야후 기호, 소수 자리, 단위)
Y = [("환율", "원/달러", "KRW=X", 1, "원"), ("환율", "달러인덱스", "DX-Y.NYB", 2, ""), ("환율", "원/100엔", "JPYKRW=X", 1, "원"),
     ("해외", "나스닥100 선물", "NQ=F", 0, ""), ("해외", "S&P500 선물", "ES=F", 0, ""), ("해외", "반도체지수", "^SOX", 0, ""),
     ("해외", "VIX 공포지수", "^VIX", 1, ""), ("해외", "니케이225", "^N225", 0, ""), ("해외", "한국 ETF(EWY)", "EWY", 2, "달러"),
     ("원자재", "금", "GC=F", 0, "달러"), ("원자재", "은", "SI=F", 2, "달러"), ("원자재", "WTI 유가", "CL=F", 2, "달러"), ("원자재", "구리", "HG=F", 2, "달러"),
     ("금리", "미국 10년", "^TNX", 2, "%"), ("금리", "미국 2년", "2Y", 2, "%")]


def tile(k, n, s, dg, u, rate=False):
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if len(s) < 5:
        raise RuntimeError(f"봉이 {len(s)}개뿐")
    v, b = float(s.iloc[-1]), float(s.iloc[-2])
    out = {"k": k, "n": n, "v": round(v, dg), "d": round(v - b, max(dg, 2) if rate else dg), "c": [float(f"{x:.6g}") for x in s.tail(30)], "t": f"{s.index[-1]:%y%m%d}", "g": dg, "u": u}
    if not rate:
        out["p"] = round((v / b - 1) * 100, 2)
    return out


def yahoo(sym):
    import time

    import yfinance as yf
    for i in range(4):  # 여러 개를 함께 받으면 야후 시간대 저장 파일이 잠깐 잠긴다
        try:
            t = yf.Ticker(sym)
            s = t.history(period="4mo", interval="1d")["Close"].copy()
            if len(s) and pd.isna(s.iloc[-1]):  # 마지막 날 종가가 아직 비어 있으면 지금 값으로
                s.iloc[-1] = float(t.fast_info["lastPrice"])
            s = s.dropna()
            if len(s) >= 5 or i == 3:
                break
        except Exception:
            if i == 3:
                raise
        time.sleep(1 + 2 * i)
    s.index = s.index.tz_localize(None).normalize()
    return s


def two_year():
    """미국 2년 국채 금리 (미국 재무부 자료, 하루 늦음)"""
    import io

    from collector import get
    y = datetime.now(KST).year
    L = []
    for a in (y - 1, y):
        try:
            t = get(f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{a}/all", params={"type": "daily_treasury_yield_curve", "field_tdr_date_value": a, "page": "", "_format": "csv"}, retries=2, timeout=15).text
            d = pd.read_csv(io.StringIO(t))
            L.append(pd.Series(d["2 Yr"].astype(float).to_numpy(), index=pd.to_datetime(d["Date"])))
        except Exception as e:
            print("재무부", a, repr(e)[:100], flush=True)
    return pd.concat(L).sort_index().tail(80)


def one(a):
    k, n, sym, dg, u = a
    s = two_year() if sym == "2Y" else yahoo(sym)
    if sym == "JPYKRW=X":
        s = s * 100
    return tile(k, n, s, dg, u, rate=k == "금리"), s


def futures():
    """코스피200 선물 (네이버 일봉)"""
    from collector import fchart
    x = fchart("FUT", "day", 60)
    return tile("국내", "코스피200 선물", x.set_index(pd.to_datetime(x["date"].astype(int).astype(str)))["close"].astype(float), 2, "")


def flow(mkt):
    """투자자별 순매수(억원): 가장 최근 거래일"""
    from collector import get
    j = get(f"https://m.stock.naver.com/api/index/{mkt}/trend", retries=2, timeout=10).json()
    f = lambda v: int(str(v).replace(",", "").replace("+", ""))
    return {"t": str(j["bizdate"])[2:], "v": [f(j["personalValue"]), f(j["foreignValue"]), f(j["institutionalValue"])]}


def fear():
    """미국 주식 공포·탐욕 (CNN)"""
    import requests
    h = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept": "application/json", "Origin": "https://edition.cnn.com", "Referer": "https://edition.cnn.com/"}
    r = requests.get("https://production.dataviz.cnn.io/index/fearandgreed/graphdata", headers=h, timeout=10)
    r.raise_for_status()
    x = r.json()["fear_and_greed"]
    return {"v": round(float(x["score"])), "w": round(float(x["previous_1_week"])), "t": str(x["timestamp"])[2:10].replace("-", "")}


def coin():
    """코인 공포·탐욕 (alternative.me)"""
    from collector import get
    d = get("https://api.alternative.me/fng/", params={"limit": 8}, retries=2, timeout=10).json()["data"]
    return {"v": int(d[0]["value"]), "w": int(d[-1]["value"]), "t": f"{datetime.fromtimestamp(int(d[0]['timestamp']), KST):%y%m%d}"}


def build():
    jobs = {("y", i): (lambda a=a: one(a)) for i, a in enumerate(Y)}
    jobs.update({"fut": futures, "KOSPI": lambda: flow("KOSPI"), "KOSDAQ": lambda: flow("KOSDAQ"), "us": fear, "coin": coin})
    got = {}

    def run(k):
        try:
            got[k] = jobs[k]()
        except Exception as e:
            print("홈 자료 실패", Y[k[1]][1] if isinstance(k, tuple) else k, repr(e)[:160], flush=True)

    with ThreadPoolExecutor(8) as p:
        list(p.map(run, jobs))
    T = ([got["fut"]] if "fut" in got else []) + [got[("y", i)][0] for i in range(len(Y)) if ("y", i) in got]
    a, b = (next((got[("y", i)][1] for i, x in enumerate(Y) if x[2] == s and ("y", i) in got), None) for s in ("^TNX", "2Y"))
    if a is not None and b is not None:  # 장단기 금리차 = 10년 - 2년 (둘 다 있는 날만)
        s = pd.concat([a, b], axis=1).dropna()
        try:
            T.append(tile("금리", "10년-2년 차이", s.iloc[:, 0] - s.iloc[:, 1], 2, "%p", rate=True))
        except Exception as e:
            print("금리차 실패", repr(e)[:120], flush=True)
    return {"at": datetime.now(KST).strftime("%m-%d %H:%M"), "tiles": T, "flow": {k: got[k] for k in ("KOSPI", "KOSDAQ") if k in got}, "fg": {k: got[k] for k in ("us", "coin") if k in got}}


if __name__ == "__main__":
    import json
    m = build()
    for t in m["tiles"]:
        print({k: v for k, v in t.items() if k != "c"}, len(t["c"]))
    print(json.dumps({k: v for k, v in m.items() if k != "tiles"}, ensure_ascii=False))
