"""내 매매 조건(국내): 사용자가 2026-12-28에 확정한 매수·매도 조건. 카드의 '내 조건' 목록과 기록이 이 파일의 결과를 쓴다.

매수: 아래 KEYS를 모두 채운 종목을 다음 거래일 시가에. 매도: 종가가 산 값보다 4% 이상 내리거나 월봉 SQZMOM이 연초록이 아니게 되면 다음 거래일 시가에.
과거 시험(2017.12~2026.1, 지금 상장된 종목과 지금의 테마 분류로): 신호 143건, 손절 41%, 이익 29%, 평균 +11.6%, 중앙값 -3.0%.
가장 크게 오른 3건을 빼면 평균 +2.6%. "묶임"(15일 종가 폭 3% 미만 제외)은 공개매수·상장폐지 예정으로 값이 묶인 종목을 빼려고 Claude가 더한 조건이다.
"""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
STOP, FEE = .04, .0025
KEYS = ["일봉", "주봉", "월봉", "시총", "위험", "하루폭", "당일", "이격", "RS", "운", "묶임"]
# 현공풍수 9운(2024~2043)·1운: 사용자가 준 산업 분류를 네이버 세부 테마 이름(앞부분)과 업종 이름에 맞춘 것
T9 = {"AI·반도체": ["의료AI", "AI 챗봇", "클라우드 컴퓨팅", "지능형로봇/인공지능", "양자암호", "유리 기판", "반도체 재료", "반도체 장비", "반도체 대표주", "반도체 기판", "CXL", "데이터센터", "온디바이스 AI", "전력반도체", "시스템반도체", "뉴로모픽", "HBM", "소캠", "퓨리오사AI", "피지컬 AI", "MLCC", "PCB(", "냉각시스템"],
      "전력·에너지": ["전선", "2차전지", "태양광에너지", "우주태양광", "수소에너지", "고체산화물", "전력설비", "전력저장장치", "스마트그리드", "원자력발전", "핵융합", "초전도체"],
      "미디어·콘텐츠": ["영상콘텐츠", "영화", "엔터테인먼트", "음원/음반", "게임", "모바일게임", "웹툰", "메타버스", "가상현실", "증강현실", "미디어(", "모바일콘텐츠", "캐릭터상품"],
      "바이오·의료": ["오가노이드", "유전자 치료제", "원격진료", "바이오시밀러", "줄기세포", "의료기기", "면역항암제", "보톡스", "mRNA", "미용기기", "비만치료제", "마이크로바이옴"],
      "디지털 금융": ["가상화폐", "블록체인", "핀테크", "전자결제", "스테이블코인", "STO", "NFT", "인터넷은행", "두나무", "토스", "카카오뱅크", "마이데이터"],
      "우주·항공·방산": ["드론", "우주항공산업", "방위산업", "스페이스X", "UAM", "항공기부품", "카메라모듈"],
      "뷰티·패션": ["화장품", "패션/의류"], "교육·지식": ["교육/온라인"], "로봇·자동화": ["로봇(", "자율주행차", "스마트팩토리", "스마트카"], "보안": ["보안주(정보)", "바이오인식", "딥페이크"]}
U9 = {"AI·반도체": ["반도체 제조업", "소프트웨어 개발", "자료처리, 호스팅", "컴퓨터 프로그래밍"], "전력·에너지": ["일차전지", "전동기, 발전기", "절연선 및 케이블", "전기업"],
      "미디어·콘텐츠": ["오디오물 출판", "영화, 비디오물", "텔레비전 방송업"], "바이오·의료": ["자연과학 및 공학", "기초 의약물질", "의료용 기기"],
      "우주·항공·방산": ["항공기,우주선", "무기 및 총포탄", "사진장비 및 광학"], "뷰티·패션": ["봉제의복", "가죽, 가방"], "교육·지식": ["일반 교습 학원", "기타 정보 서비스업"]}
T1 = {"유통": ["소매유통", "백화점", "편의점", "홈쇼핑", "면세점", "종합상사", "렌터카", "쿠팡", "마켓컬리"], "해운·조선": ["해운", "조선", "조선기자재"], "물류·수산·물": ["종합 물류", "콜드체인", "수산", "수자원", "주류업"]}
U1 = {"유통": ["종합 소매업", "기타 전문 도매업", "상품 종합 도매업", "상품 중개업", "생활용품 도매업", "기계장비 및 관련 물품 도매업", "음·식료품 및 담배 도매업", "기타 상품 전문 소매업", "섬유, 의복, 신발 및 가죽제품 소매업", "운송장비 임대업"],
      "해운·조선": ["해상 운송업", "선박 및 보트"], "물류·수산·물": ["도로 화물", "기타 운송관련", "비알코올음료", "알코올음료"]}


def base(d, w=None, st_week=None, age=None) -> dict:
    """일봉에서 뽑는 재료: 하루에 흔들리는 폭(14일 평균 %), 최근 15일 종가의 폭(%), 주봉이 매수로 바뀐 뒤 지난 거래일 수"""
    c, h, l = (d[k].to_numpy(float) for k in ("close", "high", "low"))
    if len(c) < 30:
        return {}
    pc = c[-15:-1]
    tr = np.maximum(h[-14:], pc) - np.minimum(l[-14:], pc)
    out = {"하루폭": float((tr / c[-14:]).mean() * 100), "묶임폭": float((c[-15:].max() / c[-15:].min() - 1) * 100)}
    if w is not None and st_week == 1 and age is not None and age <= 3:  # 오래된 신호는 셀 필요가 없다
        out["주봉매수일"] = week_age(d, w)
    return out


def week_age(d, w, cap=20) -> int:
    """그날그날 차트에 보이던 주봉(진행 중 포함) 슈퍼트렌드가 며칠째 매수인지. cap에서 멈춘다"""
    from indicators import supertrend
    D, W = d.index.to_period("W-SUN"), w.index.to_period("W-SUN")
    H, L, C = (w[k].to_numpy(float) for k in ("high", "low", "close"))
    dh, dl, dc = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    n = 0
    for i in range(len(d) - 1, max(-1, len(d) - 1 - cap), -1):
        s = D == D[i]
        s = np.flatnonzero(s)
        s = s[s <= i]
        k = int((W < D[i]).sum())
        t, _ = supertrend(np.r_[H[:k], dh[s].max()], np.r_[L[:k], dl[s].min()], np.r_[C[:k], dc[i]])
        if t[-1] != 1:
            break
        n += 1
    return n


def luck(df, themes) -> pd.Series:
    """9운·1운 분류: '9:AI·반도체|1:유통'. 해당 없으면 None"""
    G = {}
    for no, T in ((9, T9), (1, T1)):
        for g, ws in T.items():
            for t in themes:
                if t["n"].startswith(tuple(ws)):
                    for c in t["m"]:
                        G.setdefault(c, {})[f"{no}:{g}"] = 1
    U = [(f"{no}:{g}", tuple(ws)) for no, X in ((9, U9), (1, U1)) for g, ws in X.items()]
    out = []
    for c, u in zip(df["티커"].astype(str), df["업종"] if "업종" in df else [None] * len(df)):
        g = dict(G.get(c, {}))
        if isinstance(u, str):
            g.update({n: 1 for n, ws in U if u.startswith(ws)})
        out.append("|".join(g) or None)
    return pd.Series(out, index=df.index, dtype=object)


def add(df, risk) -> pd.DataFrame:
    """조건마다 1(충족) 0(아님) -(자료 없음)을 KEYS 순서로 이은 '내조건' 열을 붙인다. ETF는 비운다"""
    df = df.copy()
    nan = pd.Series(np.nan, index=df.index)
    g = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else nan
    bad = set((((risk or {}).get("kr") or {}).get("x") or {}))
    ok = lambda x, t: pd.Series(np.where(x.notna(), t.astype(float), np.nan), index=df.index)
    wk = g("주봉매수일").where(g("ST주") == 1)
    P = {"일봉": ok(g("ST일"), (g("ST일") == 1) & (g("ST일_경과") <= 14)),
         "주봉": ok(g("ST주"), (g("ST주") == 1) & (wk.fillna(99) <= 15)),
         "월봉": ok(g("SQZ월색"), g("SQZ월색") == 2), "시총": ok(g("시총_억"), g("시총_억") >= 5000),
         "위험": pd.Series([float(str(t) not in bad) for t in df["티커"]], index=df.index),
         "하루폭": ok(g("하루폭"), g("하루폭") < 7), "당일": ok(g("등락률"), g("등락률") < 5), "이격": ok(g("MA120이격"), g("MA120이격") <= 15),
         "RS": ok(g("RS점수"), g("RS점수") >= 80), "운": df["운"].notna().astype(float) if "운" in df else nan,
         "묶임": ok(g("묶임폭"), g("묶임폭") >= 3)}
    A = np.column_stack([P[k].to_numpy(float) for k in KEYS])
    etf = (df["시장"] == "ETF").to_numpy()
    df["내조건"] = [None if e else "".join("-" if x != x else str(int(x)) for x in a) for e, a in zip(etf, A)]
    return df


def ymd(ts) -> int:
    return int(f"{ts:%y%m%d}")


def step(L, df, bars, today, closed):
    """기록 갱신. L = {day, on, pon, log}. bars(코드) -> 일봉(날짜 색인). closed = 오늘 장이 끝났는지. 신호는 장이 끝난 뒤의 값으로만 남긴다"""
    row = {str(r["티커"]): r for r in df[["티커", "종목", "종가", "SQZ월색", "내조건"]].to_dict("records")}
    for p in L["log"]:
        if p.get("q"):
            continue
        try:
            b = bars(p["t"])
        except Exception:
            continue
        key = np.array([ymd(x) for x in b.index])
        o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
        i = np.flatnonzero(key > p["s"])
        if not len(i):
            continue
        if "b" not in p:
            p.update(b=int(key[i[0]]), bp=o[i[0]])
        fin = len(c) - (0 if closed or key[-1] != today else 1)  # 장중이면 오늘 종가는 아직 판단하지 않는다
        if "x" not in p:
            for j in range(np.flatnonzero(key == p["b"])[0], fin):
                if c[j] <= p["bp"] * (1 - STOP):
                    p.update(x=int(key[j]), w="손절 -4%")
                    break
            m = (row.get(p["t"]) or {}).get("SQZ월색")
            if "x" not in p and closed and key[-1] == today and m == m and m is not None and m != 2 and p["b"] <= today:
                p.update(x=today, w="월봉 SQZMOM 꺾임")
        z = np.flatnonzero(key > p["x"]) if "x" in p else []
        last = o[z[0]] if len(z) else c[-1]
        if len(z):
            p.update(q=int(key[z[0]]), qp=o[z[0]])
        p.update(c=float(last), r=round((last * (1 - FEE / 2) / (p["bp"] * (1 + FEE / 2)) - 1) * 100, 1))
    if closed:
        if L.get("day") != today:
            L.update(day=today, pon=L.get("on", []))
        on = [t for t, r in row.items() if isinstance(r["내조건"], str) and set(r["내조건"]) == {"1"}]
        have = {p["t"] for p in L["log"] if not p.get("q")} | {p["t"] for p in L["log"] if p["s"] == today}
        for t in on:
            if t not in have and t not in L["pon"]:
                L["log"].append({"t": t, "n": row[t]["종목"], "s": today, "sp": row[t]["종가"]})
        L["on"] = on
    L["log"] = L["log"][-300:]
    return L


def update(df, path):
    """data/mine.json에 앞으로의 신호와 성적을 쌓는다"""
    from collector import closed_flags, fchart

    def bars(code, n=260):
        x = fchart(code, "day", n)
        return x.set_index(pd.to_datetime(x["date"].astype(int).astype(str)))

    try:
        L = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        L = {"log": [], "on": [], "pon": [], "from": ymd(datetime.now(KST))}
    last = bars("KOSPI", 5).index[-1]
    today, now = ymd(last), ymd(datetime.now(KST))
    L = step(L, df, bars, today, today < now or bool(closed_flags("kr", last)[0]))
    path.write_text(json.dumps(L, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return L


# =========================================================
# 공통점 모델 (국내 TOP 5, 2026-12-29 사용자가 정함): 6/19 뒤 일·주봉 슈퍼트렌드 매수 신호가 나고 50% 넘게 오른 30개가 신호 난 날 함께 보인 모습
# 매수: KEYS3을 채운 종목을 다음 거래일 시가에. 유명 이론 9가지(THEORY3)는 NEED3개 이상, 나머지는 모두 (12/29 밤 사용자가 9개 모두 → 6개로 낮춤). 매도: 그 30개가 최고점에서 함께 보인 모습(PEAK)이 되면 다음 거래일 시가에. 손절은 없다
# 그 전의 '새 모델'은 git 기록 e74d22f에 있다
# =========================================================
KEYS3 = ["일봉", "주봉", "첫날", "RSI", "볼린저", "1개월", "RS", "거래량", "SQZ일", "SQZ월", "PBR", "흑자", "파동", "그레이엄",
         "매물대", "와이코프", "와인스타인", "갠", "캔슬림", "캔들", "패턴", "하모닉", "위험"]
THEORY3 = ("그레이엄", "매물대", "와이코프", "와인스타인", "갠", "캔슬림", "캔들", "패턴", "하모닉")
NEED3 = 6
TH = ("캔들", "패턴", "매물대", "피보", "다우", "단계", "와이코프", "하모닉", "갠")  # theory.KEYS와 같은 순서


def _theory(s):
    """'이론' 글자를 {이름: (판정, 번호)}로. 자료가 없으면 빈 사전"""
    out = {}
    for k, x in zip(TH, s.split("|") if isinstance(s, str) else []):
        if ":" in x:
            j, v = x.split(":", 1)
            v = v.split(",")[0]
            out[k] = (float(j) if j else np.nan, float(v) if v else np.nan)
    return out


def canslim(df, risk) -> pd.Series:
    """카드의 캔슬림 판정(1 좋음, 0 보통, -1 나쁨)과 같은 계산"""
    g = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
    C = ((risk or {}).get("kr") or {}).get("c") or {}
    q = [C.get(str(t)) or [None, None] for t in df["티커"]]
    one = lambda x, t: np.where(x.notna(), t.astype(float), np.nan)
    f = lambda i: pd.Series([float(x[i]) if len(x) > i and x[i] is not None else np.nan for x in q], index=df.index)
    y, roe = f(1), g("ROE")
    A = np.column_stack([one(f(0), f(0) >= 25), np.where(y.notna(), (y >= 25).astype(float), one(roe, roe >= 17)), one(g("52주고점대비"), g("52주고점대비") >= -15),
                         one(g("OBV상태"), g("OBV상태") > 0), one(g("RS점수"), g("RS점수") >= 80), one(g("시장상승"), g("시장상승") == 1)])
    n, k = np.nansum(A, 1), np.isfinite(A).sum(1)
    r = n / np.maximum(k, 1)
    return pd.Series(np.where(k < 4, np.nan, np.where(r >= .8, 1., np.where(r < .5, -1., 0.))), index=df.index)


def add3(df, risk) -> pd.DataFrame:
    """조건마다 1/0/-를 KEYS3 순서로 이은 '공통조건' 열을 붙인다. ETF는 비운다"""
    df = df.copy()
    nan = pd.Series(np.nan, index=df.index)
    g = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else nan
    ok = lambda x, t: pd.Series(np.where(x.notna(), t.astype(float), np.nan), index=df.index)
    bad = set((((risk or {}).get("kr") or {}).get("x") or {}))
    T = [_theory(s) for s in df["이론"]] if "이론" in df else [{}] * len(df)
    jd = lambda k: pd.Series([t[k][0] if k in t else np.nan for t in T], index=df.index)
    no = lambda k: pd.Series([t[k][1] if k in t else np.nan for t in T], index=df.index)
    p, eps, bps = g("종가"), g("EPS"), g("BPS")
    both = (g("ST일") == 1) & (g("ST주") == 1)
    first = both & (g("ST주_경과") == 0) & ((g("ST일_경과") == 0) | (g("주봉매수일") == 1))
    fair = np.sqrt((22.5 * eps * bps).where((eps > 0) & (bps > 0)))
    cs = canslim(df, risk)
    P = {"일봉": ok(g("ST일"), g("ST일") == 1), "주봉": ok(g("ST주"), (g("ST주") == 1) & (g("ST주_경과") == 0)), "첫날": ok(g("ST주"), first),
         "RSI": ok(g("RSI14"), g("RSI14") >= 65), "볼린저": ok(g("볼밴위치"), g("볼밴위치") >= 97), "1개월": ok(g("수익률1M"), g("수익률1M") >= 11),
         "RS": ok(g("RS점수"), g("RS점수") >= 67), "거래량": ok(g("거래량비율"), g("거래량비율") >= 1.5), "SQZ일": ok(g("SQZ색"), g("SQZ색") == 2),
         "SQZ월": ok(g("SQZ월색"), g("SQZ월색").abs() == 2), "PBR": ok(bps, (bps > 0) & (p / bps.where(bps > 0) <= 2.5)), "흑자": ok(eps, eps > 0),
         "파동": ok(g("파동"), g("파동").isin([1, 12, 3])), "그레이엄": ok(eps + bps, fair >= p), "매물대": ok(jd("매물대"), jd("매물대") == 1),
         "와이코프": ok(no("와이코프"), no("와이코프") == 2), "와인스타인": ok(g("와인스타인"), g("와인스타인") == 1), "갠": ok(jd("갠"), jd("갠") == 1),
         "캔슬림": ok(cs, cs == 0), "캔들": ok(no("캔들"), no("캔들") == 0), "패턴": ok(no("패턴"), no("패턴") == 0), "하모닉": ok(no("하모닉"), no("하모닉") == 0),
         "위험": pd.Series([float(str(t) not in bad) for t in df["티커"]], index=df.index)}
    A = np.column_stack([P[k].to_numpy(float) for k in KEYS3])
    etf = (df["시장"] == "ETF").to_numpy()
    df["공통조건"] = [None if e else "".join("-" if x != x else str(int(x)) for x in a) for e, a in zip(etf, A)]
    return df


def met3(v) -> bool:
    """'공통조건' 글자가 매수 조건을 채웠는지: 이론은 NEED3개 이상, 나머지는 모두"""
    if not isinstance(v, str) or len(v) != len(KEYS3):
        return False
    d = dict(zip(KEYS3, v))
    return all(d[k] == "1" for k in KEYS3 if k not in THEORY3) and sum(d[k] == "1" for k in THEORY3) >= NEED3


def peak(df) -> pd.Series:
    """고점 모습(PEAK): 일·주봉 슈퍼트렌드 매수, 주봉 SQZMOM 연초록, 이치모쿠 일봉 삼역호전, RS 98 이상, 1년 저점의 2.2배 이상"""
    g = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
    return (g("ST일") == 1) & (g("ST주") == 1) & (g("SQZ주색") == 2) & (g("이치모쿠일") == 1) & (g("RS점수") >= 98) & (g("저점대비") >= 120)


def step3(L, df, bars, today, closed):
    """공통점 모델 기록 갱신. h=1은 과거 시험으로 채운 매매"""
    top = {str(t) for t, x in zip(df["티커"], peak(df)) if x}
    for p in L["log"]:
        if p.get("q"):
            continue
        try:
            b = bars(p["t"])
        except Exception:
            continue
        key = np.array([ymd(x) for x in b.index])
        o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
        i = np.flatnonzero(key > p["s"])
        if not len(i):
            continue
        if "b" not in p:
            p.update(b=int(key[i[0]]), bp=float(o[i[0]]))
        if closed and "x" not in p and today >= p["b"] and p["t"] in top:
            p.update(x=today, w="고점 모습")
        z = np.flatnonzero(key > p["x"]) if "x" in p else []
        last = o[z[0]] if len(z) else c[-1]
        if len(z):
            p.update(q=int(key[z[0]]), qp=float(o[z[0]]))
        p.update(c=float(last), r=round(float(last * (1 - FEE / 2) / (p["bp"] * (1 + FEE / 2)) - 1) * 100, 1))
    if closed and L.get("day") != today:
        L["day"] = today
        held = {p["t"] for p in L["log"] if not p.get("q")}
        s = df[np.array([met3(v) for v in df["공통조건"]], bool)].sort_values("RS점수", ascending=False)
        for r in s.to_dict("records"):
            if str(r["티커"]) not in held:
                L["log"].append({"t": str(r["티커"]), "n": r["종목"], "s": today, "sp": r["종가"]})
    L["log"] = L["log"][-600:]
    return L


def update3(df, path):
    from pathlib import Path

    from collector import closed_flags, fchart

    def bars(code, n=260):
        x = fchart(code, "day", n)
        return x.set_index(pd.to_datetime(x["date"].astype(int).astype(str)))

    try:
        L = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # 처음에는 최근 6개월 과거 시험 매매로 채운다
        L = {"log": json.loads((Path(__file__).parent / "mine3_seed.json").read_text(encoding="utf-8")), "from": ymd(datetime.now(KST))}
    if L.get("need") != NEED3:
        seed = json.loads((Path(__file__).parent / "mine3_seed.json").read_text(encoding="utf-8"))
        L["log"], L["need"] = seed + [p for p in L["log"] if not p.get("h")], NEED3
        L.pop("day", None)  # 마지막 장 마감 신호를 새 규칙으로 다시 적는다
    last = bars("KOSPI", 5).index[-1]
    today, now = ymd(last), ymd(datetime.now(KST))
    L = step3(L, df, bars, today, today < now or bool(closed_flags("kr", last)[0]))
    path.write_text(json.dumps(L, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return L
