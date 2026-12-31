"""세계에서 돈이 몰리는 테마와 많이 찾는 종목. (약 10초)

- 세계 테마: 미국에 상장된 테마 ETF의 1주·1개월 상승률과 거래대금 증가(최근 5일 ÷ 그 전 60일 평균)를 테마끼리 비교한다.
  몰림 점수 = 1주 상승률 순위 30% + 1개월 상승률 순위 40% + 거래대금 증가 순위 30% (0~100). ETF에 실제로 들어온 돈(설정액)은 무료 자료가 없어 쓰지 않는다.
- 국내 관련주: 뜻이 같은 네이버 세부 테마의 종목 가운데 RS가 높은 순서 (시가총액 3,000억 원 이상, 위험 종목 제외)
- 많이 찾는 종목: 네이버 금융의 검색 상위 종목
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

KST = timezone(timedelta(hours=9))
# (이름, 미국 ETF, 국내 세부 테마 이름의 앞부분, 운)
W = [("반도체", "SMH", ["반도체 대표주", "HBM", "반도체 장비"], 9), ("소프트웨어", "IGV", ["클라우드 컴퓨팅", "AI 챗봇"], 9), ("사이버보안", "CIBR", ["보안주(정보)"], 9), ("로봇·자동화", "BOTZ", ["로봇(", "피지컬 AI"], 9),
     ("양자컴퓨팅", "QTUM", ["양자암호"], 9), ("클라우드", "SKYY", ["클라우드 컴퓨팅", "데이터센터"], 9), ("전력망", "GRID", ["전력설비", "전선"], 9), ("원자력·우라늄", "URA", ["원자력발전"], 9), ("태양광", "TAN", ["태양광에너지"], 9),
     ("방산", "ITA", ["방위산업"], 9), ("우주", "UFO", ["우주항공산업", "스페이스X"], 9), ("바이오", "XBI", ["바이오시밀러", "면역항암제"], 9), ("의료기기", "IHI", ["의료기기"], 9), ("제약", "PPH", ["제약업체", "비만치료제"], 9),
     ("리튬·전지", "LIT", ["2차전지(소재", "리튬"], 9), ("희토류", "REMX", ["희귀금속"], None), ("구리", "COPX", ["비철금속"], None), ("금광", "GDX", ["귀금속"], None), ("석유·가스", "XLE", ["정유", "LPG"], None),
     ("은행", "KBE", ["은행"], None), ("핀테크", "FINX", ["핀테크", "전자결제"], 9), ("블록체인", "BLOK", ["블록체인", "가상화폐"], 9), ("게임", "ESPO", ["게임"], 9), ("온라인 쇼핑", "ONLN", ["소매유통", "홈쇼핑"], 1), ("여행·항공", "JETS", ["항공/저가", "여행"], None),
     ("해운", "BOAT", ["해운"], 1), ("물", "PHO", ["수자원"], 1), ("농업", "MOO", ["농업", "비료"], None), ("중국 인터넷", "KWEB", [], None), ("인도", "INDA", [], None), ("일본", "EWJ", [], None), ("유럽", "VGK", [], None)]


def bars(sym):
    import yfinance as yf
    for i in range(4):
        try:
            t = yf.Ticker(sym)
            x = t.history(period="6mo", interval="1d")[["Close", "Volume"]]
            if len(x) and pd.isna(x["Close"].iloc[-1]):  # 장이 끝난 뒤 몇 시간은 마지막 날 종가가 비어 올 때가 있다
                x.iloc[-1, 0] = float(t.fast_info["lastPrice"])
            x = x.dropna()
            if len(x) >= 70:
                return x
        except Exception:
            if i == 3:
                raise
        time.sleep(1 + 2 * i)
    raise RuntimeError(f"{sym} 봉이 부족")


def related(keys, T, R, k=3):
    s = {str(c) for t in T if t["n"].startswith(tuple(keys)) for c in t["m"]} if keys else set()
    x = R[R["티커"].isin(s)].sort_values("RS점수", ascending=False).head(k)
    return [[a, b, None if pd.isna(c) else round(float(c), 2)] for a, b, c in zip(x["티커"], x["종목"], x["등락률"])]


def searched():
    """네이버 증권 '인기 검색' 종목 10개: [종목코드, 이름]"""
    from collector import get
    err = []
    for u, p in (("https://stock.naver.com/api/domestic/market/stock/default", {"tradeType": "KRX", "marketType": "ALL", "orderType": "searchTop", "startIdx": 0, "pageSize": 20}),
                 ("https://m.stock.naver.com/api/stocks/searchTop/all", {"page": 1, "pageSize": 20}), ("https://m.stock.naver.com/front-api/domestic/stock/searchTop", {"page": 1, "pageSize": 20})):
        try:
            j = get(u, params=p, retries=1, timeout=10).json()
            L = j if isinstance(j, list) else j.get("stocks") or j.get("result") or j.get("datas") or []
            L = L.get("stocks") if isinstance(L, dict) else L
            out = [[str(x.get("itemcode") or x.get("itemCode")), x.get("itemname") or x.get("stockName") or x.get("itemName")] for x in L or []]
            out = [x for x in out if re.fullmatch(r"[0-9A-Z]{6}", x[0]) and x[1]]
            if len(out) >= 5:
                print("검색 상위", u, flush=True)
                return out[:10]
            err.append(f"{u} {str(j)[:300]}")
        except Exception as e:
            err.append(f"{u} {e!r}"[:300])
    raise RuntimeError(" | ".join(err))


def build(src=Path("data")):
    got = {}

    def run(w):
        try:
            got[w[1]] = bars(w[1])
        except Exception as e:
            print("세계 테마 실패", w[0], repr(e)[:120], flush=True)

    with ThreadPoolExecutor(6) as p:
        list(p.map(run, W))
    out = {"at": datetime.now(KST).strftime("%m-%d %H:%M")}
    try:
        out["hot"] = searched()
    except Exception as e:
        print("검색 상위 실패", repr(e)[:1200], flush=True)
    if len(got) >= 15:
        T = json.loads((src / "theme_map.json").read_text(encoding="utf-8")) if (src / "theme_map.json").exists() else []
        j = json.loads((src / "kr.json").read_text(encoding="utf-8"))
        R = pd.DataFrame(j["data"], columns=j["columns"])
        R["티커"] = R["티커"].astype(str)
        try:
            bad = set((((json.loads((src / "meta.json").read_text(encoding="utf-8")).get("risk") or {}).get("kr") or {}).get("x") or {}))
        except Exception:
            bad = set()
        R = R[(pd.to_numeric(R["시총_억"], errors="coerce") >= 3000) & (R["시장"] != "ETF") & ~R["티커"].isin(bad)]
        L = []
        for n, s, keys, lk in W:
            if s not in got:
                continue
            c, v = got[s]["Close"], got[s]["Close"] * got[s]["Volume"]
            L.append({"n": n, "e": s, "r": [round((c.iloc[-1] / c.iloc[-1 - k] - 1) * 100, 1) for k in (1, 5, 21, 63)], "v": round(float(v.iloc[-5:].mean() / v.iloc[-65:-5].mean()), 2),
                      "c": [float(f"{x:.5g}") for x in c.tail(40)], "t": f"{c.index[-1]:%y%m%d}", "kr": related(keys, T, R), **({"lk": lk} if lk else {})})
        q = lambda f: pd.Series([f(x) for x in L]).rank(pct=True) * 100
        md = pd.Series([x["v"] for x in L]).median()  # 연휴처럼 시장 전체 거래가 줄어드는 때가 있어, 테마 가운데 값과 비교한다
        for x in L:
            x["v"] = round(x["v"] / md, 2)
        sc = q(lambda x: x["r"][1]) * .3 + q(lambda x: x["r"][2]) * .4 + q(lambda x: x["v"]) * .3
        for x, z in zip(L, sc):
            x["s"] = round(float(z))
        out["list"] = sorted(L, key=lambda x: -x["s"])
    return out


if __name__ == "__main__":
    m = build()
    print(m.get("hot"))
    for x in m.get("list", []):
        print({k: v for k, v in x.items() if k != "c"})
