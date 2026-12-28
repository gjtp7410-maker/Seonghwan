"""
테마 순위: 테마마다 대표 ETF 하나를 골라 추세·모멘텀·상대강도로 순위를 매긴다. (약 10초)

- 대표 ETF: 네이버 '국내 업종/테마' ETF 중 이름이 맞는 것에서 시총이 가장 큰 것 (레버리지·인버스·커버드콜 등은 제외)
- 대장주: 대표 ETF가 많이 담은 국내 종목 순서
- 해외 테마: 국내에 상장된 해외 ETF를 코드로 지정 (FOREIGN)
- 모멘텀: 테마끼리 비교한 백분위(0~100)를 1주 30%, 1개월 40%, 3개월 30%로 합친 값
- RS: 3개월 수익률의 테마 간 백분위 (1~99). 1개월 전·3개월 전 값도 함께
- 종합 점수: 슈퍼트렌드 추세 40%(일 1 : 주 2 : 월 3) + 모멘텀 30% + RS 30%
- 상태: 대표 ETF 가격이 20일선·60일선 위인지로 정한다 (2=둘 다 위, 1=20일선만 위, -1=60일선만 위, -2=둘 다 아래)
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd

from collector import closed_flags, fchart, get
from indicators import chandelier, signals
import numpy as np

from score import scorecard

KST = timezone(timedelta(hours=9))
SKIP = re.compile(r"레버리지|인버스|커버드콜|단일종목|고정|채권|선물|2X|미국|글로벌|K-글로벌")
WEIGHT = {5: .3, 21: .4, 63: .3}
DAYS = 120  # 차트용 종가 개수

# (테마, 이름에 들어갈 말, 빼는 말, 먼저 쓸 ETF)
THEMES = [
    ("반도체", "반도체", "소부장|장비|공정|비메모리|2차전지|밸류체인|전략산업", None),
    ("반도체 소부장", "반도체.*(소부장|장비|공정)", None, None),
    ("전력기기", "전력기기|전력설비|AI전력|전력인프라", None, None),
    ("광통신·통신장비", "광통신", None, None),
    ("2차전지", "2차전지", "소재|소부장|양극재|반도체|친환경차", None),
    ("2차전지 소재", "2차전지.*(소재|소부장|양극재)", "반도체", None),
    ("전고체 배터리", "전고체", None, None),
    ("로봇", "로봇", "현대차", "0148J0"),
    ("자동차", "자동차", "소부장", None),
    ("방산", "방산", None, None),
    ("우주항공", "우주항공", None, None),
    ("조선", "조선", "기자재", None),
    ("원자력", "원자력|SMR", None, None),
    ("신재생·태양광", "신재생|태양광|친환경에너지", None, None),
    ("수소", "수소", "필수소비재|수소차", None),
    ("바이오", "바이오", "헬스케어|시밀러", "364970"),
    ("헬스케어", "헬스케어", "바이오", None),
    ("의료기기", "의료기기", None, None),
    ("은행", "은행", None, "091170"),
    ("증권", "증권", None, None),
    ("보험", "보험", None, None),
    ("지주회사", "지주회사", None, None),
    ("고배당", "고배당주", None, None),
    ("리츠", "리츠", None, None),
    ("건설", "건설", None, None),
    ("철강", "철강", None, None),
    ("에너지·화학", "에너지화학", None, None),
    ("운송", "운송", None, None),
    ("화장품", "화장품|뷰티", None, None),
    ("음식료", "푸드|음식료", None, None),
    ("엔터(K팝)", "KPOP|K-POP", None, None),
    ("미디어·콘텐츠", "미디어컨텐츠|K콘텐츠|K컬처", None, None),
    ("게임", "게임", None, None),
    ("인터넷·소프트웨어", "소프트웨어|인터넷", "AI소프트웨어", None),
    ("AI 소프트웨어", "소버린|AI소프트웨어|생성형AI", None, None),
    ("여행·레저", "여행레저", "엔터", None),
    ("중국 소비", "중국소비", None, None),
]


# 해외 테마 (이름, ETF 코드)
FOREIGN = [("사이버보안", "418670"), ("미국 배당", "458730"), ("미국 반도체", "381180"), ("미국 빅테크", "381170"), ("미국 AI 전력", "487230"),
           ("미국 AI 소프트웨어", "481180"), ("양자컴퓨팅", "0023A0"), ("미국 로봇", "0038A0"), ("글로벌 원자력", "442320"), ("미국 바이오", "203780"),
           ("석유·가스", "218420"), ("리튬·2차전지", "394670"), ("중국 테크", "371160"), ("중국 전기차", "371460"), ("인도", "453810"), ("일본", "241180"),
           ("금", "411060"), ("구리", "160580")]


def etf_list():
    r = get("https://finance.naver.com/api/sise/etfItemList.nhn", retries=2, timeout=10)
    L = json.loads(r.content.decode("euc-kr", "replace"))["result"]["etfItemList"]
    return [x for x in L if x["etfTabCode"] == 2 and not SKIP.search(x["itemname"])], {x["itemcode"]: x for x in L}


def closes(code):
    x = fchart(code, "day", 220)
    return pd.Series(x["close"].to_numpy(float), index=x["date"].astype(int))


def card(code):
    """대표 ETF의 매수·매도 점수와 파동. 종목 카드와 같은 계산"""
    try:
        d, w, m = (x.set_index(pd.to_datetime(x["date"].astype(int).astype(str))) for x in (fchart(code, "day", 500), fchart(code, "week", 200), fchart(code, "month", 120)))
        _, wc, mc = closed_flags("kr", d.index[-1])
        x = scorecard(d, w, m, "kr", wc, mc)
        keys = {"매수점수": "b", "매도점수": "q", "파동": "w", "파동목표1": "t1", "파동목표2": "t2", "파동무효": "iv", "파동점": "wp", "파동점수": "wsc", "파동극값": "wx", "큰파동": "wu", "큰파동점": "wv", "파동정점": "wz", "과열일": "hd", "과열주": "hw", "과열월": "hm", "추세경과": "ag", "샹들리에": "gd"}
        x["샹들리에"] = round(chandelier(*(d[k].to_numpy(float) for k in ("high", "low", "close"))))
        g = signals(d, w, m, wc)
        x["st"], x["sa"] = [g.get(f"ST{t}") for t in "일주월"], [None if g.get(f"ST{t}_경과") is None else int(g[f"ST{t}_경과"]) for t in "일주월"]
        keys |= {"st": "st", "sa": "sa"}
        return {v: x[k] for k, v in keys.items() if k in x} | {"px": float(d["close"].iloc[-1])}
    except Exception as e:
        print("테마 점수 실패", code, repr(e)[:120], flush=True)
        return {}


def holdings(code):
    j = get(f"https://stock.naver.com/api/domestic/detail/{code}/ETFComponent", retries=2, timeout=10,
            params={"startIdx": 0, "pageSize": 30}).json()
    out = [[x["componentItemCode"], round(float(x["weight"]), 1)] for x in j
           if re.fullmatch(r"[0-9A-Z]{6}", x.get("componentItemCode") or "") and x.get("weight")]
    return sorted(out, key=lambda x: -x[1])[:10]


def one(theme, L):
    """대표 ETF의 종가·구성종목. 상장한 지 얼마 안 돼 3개월 수익률이 없으면 다음 ETF를 쓴다"""
    name, inc, exc, first = theme
    c = [x for x in L if re.search(inc, x["itemname"]) and not (exc and re.search(exc, x["itemname"]))]
    c.sort(key=lambda x: (x["itemcode"] != first, -x["marketSum"]))
    for x in c[:4]:
        try:
            s = closes(x["itemcode"])
            if len(s) < 70:
                continue
            h = holdings(x["itemcode"])
            if len(h) < 3:
                continue
        except Exception as e:
            print("테마", name, x["itemname"], repr(e)[:120], flush=True)
            continue
        more = [[y["itemcode"], y["itemname"], round(y["marketSum"])] for y in c if y is not x][:4]
        return {"n": name, "e": x["itemcode"], "en": x["itemname"], "cap": round(x["marketSum"]), "h": h, "x": more, "s": s, "sc": card(x["itemcode"])}
    print("테마 제외", name, [x["itemname"] for x in c[:4]], flush=True)


def foreign(theme, A):
    """해외 테마: 정해 둔 ETF 하나"""
    n, code = theme
    try:
        x, s = A[code], closes(code)
        if len(s) >= 70:
            return {"n": n, "e": code, "en": x["itemname"], "cap": round(x["marketSum"]), "h": [], "x": [], "s": s, "sc": card(code), "f": 1}
    except Exception as e:
        print("해외 테마 실패", n, repr(e)[:120], flush=True)


def rs(P: pd.DataFrame, back=0) -> pd.Series:
    """3개월 수익률의 테마 간 백분위 1~99"""
    P = P.iloc[:len(P) - back] if back else P
    return (P.iloc[-1] / P.iloc[-64] - 1).rank(pct=True) * 98 + 1


def score(P: pd.DataFrame, back=0) -> pd.Series:
    """back거래일 전 기준 점수. P: 날짜 × 테마 종가"""
    P = P.iloc[:len(P) - back] if back else P
    return sum(w * ((P.iloc[-1] / P.iloc[-1 - n] - 1).rank(pct=True) - .5 / P.shape[1]) * 100 for n, w in WEIGHT.items())


def build():
    L, ALL = etf_list()
    with ThreadPoolExecutor(max_workers=8) as ex:
        base = ex.submit(closes, "KOSPI")
        T = [t for t in ex.map(lambda t: one(t, L), THEMES) if t]
        if len(T) < len(THEMES) * .6:
            raise RuntimeError(f"테마를 {len(T)}개만 받음")
        T += [t for t in ex.map(lambda t: foreign(t, ALL), FOREIGN) if t]
        base = base.result()
    base = base[~base.index.duplicated(keep="last")].sort_index()
    P = pd.DataFrame({t["n"]: t["s"][~t["s"].index.duplicated(keep="last")] for t in T}).reindex(base.index).ffill()
    ret = lambda s: [round(float(s.iloc[-1] / s.iloc[-1 - n] - 1) * 100, 2) for n in (1, 5, 21, 63)]
    mom, old, R0 = score(P), score(P, 5), [rs(P, b) for b in (0, 21, 63)]
    tr = pd.Series({t["n"]: sum(w * (.5 if v is None else v == 1) for w, v in zip((1, 2, 3), t["sc"].get("st") or [None] * 3)) / 6 * 100 for t in T})
    now = .4 * tr + .3 * mom + .3 * R0[0]
    rk, rm, ro = (x.rank(ascending=False, method="first").astype(int) for x in (now, mom, old))
    num = lambda v: None if pd.isna(v) else round(float(v))
    out = []
    for t in T:
        s = P[t["n"]].dropna()
        a, b = s.iloc[-1] > s.tail(20).mean(), s.iloc[-1] > s.tail(60).mean()
        c = P[t["n"]].tail(DAYS)
        out.append({"n": t["n"], "e": t["e"], "en": t["en"], "cap": t["cap"], "r": ret(s), "s": round(float(now[t["n"]]), 1),
                    "k": int(rk[t["n"]]), "mv": int(ro[t["n"]] - rm[t["n"]]), "m": num(mom[t["n"]]), "rs": [num(z[t["n"]]) for z in R0], **({"f": 1} if t.get("f") else {}), "st": 2 if a and b else 1 if a else -1 if b else -2,
                    "c": [None if pd.isna(v) else int(v) for v in c], "h": t["h"], "x": t["x"], **({"sc": t["sc"]} if t["sc"] else {})})
    out.sort(key=lambda x: x["k"])
    print("테마", [(x["k"], x["n"], x["st"]) for x in out], flush=True)
    return {"at": f"{datetime.now(KST):%m-%d %H:%M}", "d": [int(x) for x in base.index[-DAYS:]],
            "base": {"n": "코스피", "r": ret(base), "c": [round(v, 1) for v in base.tail(DAYS)]}, "list": out}


# ---------- 종목별 테마 점수: 네이버 세부 테마 260여 개 ----------
def naver_map(path):
    """[{n: 테마, m: [종목코드]}]. 받지 못하면 지난번에 저장한 것을 쓴다"""
    J = lambda u, p: get(u, retries=3, timeout=12, params={"page": p, "pageSize": 100}).json()
    U = "https://m.stock.naver.com/api/stocks/theme"

    def members(t):
        L, p = [], 1
        while p <= 5:
            s = J(f"{U}/{t['no']}", p).get("stocks") or []
            L += [x["itemCode"] for x in s]
            if len(s) < 100:
                break
            p += 1
        return {"n": t["name"], "m": L}

    try:
        T, p = {}, 1
        while p <= 10:
            g = J(U, p).get("groups") or []
            T.update({x["no"]: x for x in g})
            if len(g) < 100:
                break
            p += 1
        with ThreadPoolExecutor(max_workers=6) as ex:
            R = [t for t in ex.map(members, T.values()) if t["m"]]
        if len(R) < 150:
            raise RuntimeError(f"테마를 {len(R)}개만 받음")
        path.write_text(json.dumps(R, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        return R
    except Exception as e:
        print("세부 테마 받기 실패, 저장본 사용:", repr(e)[:150], flush=True)
        return json.loads(path.read_text(encoding="utf-8"))


def stock_scores(df, path):
    """
    테마점수(0~100): 종목이 속한 테마 가운데 가장 강한 것의 점수. 그 종목 자신은 빼고 센다.
    테마의 힘 = 5일 상승률, 20일 상승률, 거래대금 증가(5일 평균/60일 평균)를 테마끼리 비교한 백분위의 평균
    테마들: '이름:점수|…' 센 순서로 3개까지
    returns df, [[테마, 점수, 5일 %, 20일 %, 거래대금 배수, 종목 수, 많이 오른 종목 3개]]
    """
    x = df.set_index("티커")[["_r5", "_r20", "_v5", "_v60"]].astype(float)
    x = x[x.notna().all(axis=1) & (x["_v60"] > 0) & (df.set_index("티커")["시장"] != "ETF")]
    x["_r5"], x["_r20"] = x["_r5"].clip(-.3, .5), x["_r20"].clip(-.5, 1)  # 한 종목이 테마를 끌고 가지 않게
    T = [(t["n"], [c for c in dict.fromkeys(t["m"]) if c in x.index]) for t in naver_map(path) if 5 <= len(t["m"]) <= 150 and "신규상장" not in t["n"]]
    T = [t for t in T if len(t[1]) >= 5]
    S = np.array([x.loc[m].sum().to_numpy() for _, m in T]); N = np.array([len(m) for _, m in T])
    M = np.column_stack([S[:, 0] / N, S[:, 1] / N, np.log(np.maximum(S[:, 2], 1) / np.maximum(S[:, 3], 1))]); Q = np.sort(M, axis=0)
    pct = lambda v: np.mean([np.searchsorted(Q[:, i], v[i]) / len(T) * 100 for i in range(3)])
    B = {}
    for (n, m), s, k in zip(T, S, N):
        for c in m:
            a = s - x.loc[c].to_numpy()
            B.setdefault(c, []).append((pct((a[0] / (k - 1), a[1] / (k - 1), np.log(max(a[2], 1) / max(a[3], 1)))), n))
    B = {c: sorted(v, reverse=True)[:3] for c, v in B.items()}
    df = df.copy()
    df["테마점수"] = df["티커"].map({c: round(v[0][0]) for c, v in B.items()})
    df["테마들"] = df["티커"].map({c: "|".join(f"{n.replace('|', ' ').replace(':', ' ')}:{p:.0f}" for p, n in v) for c, v in B.items()})
    nm = df.set_index("티커")["종목"]
    R = [[n, round(float(pct(v))), round(s[0] / k * 100, 1), round(s[1] / k * 100, 1), round(float(np.exp(v[2])), 2), int(k), [str(nm[c]) for c in x.loc[m, "_r5"].nlargest(3).index]] for (n, m), v, s, k in zip(T, M, S, N)]
    return df, sorted(R, key=lambda z: -z[1])
