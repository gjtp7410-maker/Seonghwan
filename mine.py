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
    out["고점20"] = float(h[-21:-1].max())  # 오늘을 뺀 최근 20일 최고가
    out["이평20"] = float(pd.Series(c[:-1]).ewm(span=20, adjust=False).mean().iloc[-1])  # 어제까지의 20일 지수이평. 오늘 종가가 이보다 낮으면 오늘 이평보다도 낮다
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
# 새 모델 (국내 TOP 5, 2026-12-29): 매매법·지표·9운을 섞은 약 1,000만 조합 시험에서 고른 조건
# 매수: 시장 조건이 켜져 있고 KEYS2를 모두 채운 종목을 52주 고점에 가까운 순서로 최대 5개, 다음 거래일 시가에
# 매도: 20일 지수이평 이탈, 산 값 -5%, 산 뒤 최고 종가 -10%, +50%, 20거래일 경과, 시장 조건 꺼짐 가운데 먼저 오는 것. 다음 거래일 시가에
# =========================================================
KEYS2 = ["일봉", "주봉", "월봉", "돌파", "RS", "이격", "하루폭", "9운", "시총", "위험", "묶임"]
SLOTS2, HOLD2, COOL2 = 5, 20, 10


def add2(df, risk) -> pd.DataFrame:
    df = df.copy()
    nan = pd.Series(np.nan, index=df.index)
    g = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else nan
    bad = set((((risk or {}).get("kr") or {}).get("x") or {}))
    ok = lambda x, t: pd.Series(np.where(x.notna(), t.astype(float), np.nan), index=df.index)
    P = {"일봉": ok(g("ST일"), g("ST일") == 1), "주봉": ok(g("ST주"), g("ST주") == 1), "월봉": ok(g("ST월"), g("ST월") == 1),
         "돌파": ok(g("고점20"), g("종가") > g("고점20")), "RS": ok(g("RS점수"), g("RS점수") >= 80), "이격": ok(g("MA120이격"), g("MA120이격") <= 30),
         "하루폭": ok(g("하루폭"), g("하루폭") < 7), "9운": df["운"].fillna("").astype(str).str.contains("9:").astype(float) if "운" in df else nan,
         "시총": ok(g("시총_억"), g("시총_억") >= 5000), "위험": pd.Series([float(str(t) not in bad) for t in df["티커"]], index=df.index),
         "묶임": ok(g("묶임폭"), g("묶임폭") >= 3)}
    A = np.column_stack([P[k].to_numpy(float) for k in KEYS2])
    etf = (df["시장"] == "ETF").to_numpy()
    df["새조건"] = [None if e else "".join("-" if x != x else str(int(x)) for x in a) for e, a in zip(etf, A)]
    return df


def breadth60(df, risk) -> float:
    """시총 5,000억 이상 종목 가운데 60일선 위에 있는 비율(%)"""
    bad = set((((risk or {}).get("kr") or {}).get("x") or {}))
    m = pd.to_numeric(df["MA60이격"], errors="coerce")
    s = (df["시장"] != "ETF") & (df["시총_억"] >= 5000) & m.notna() & ~df["티커"].astype(str).isin(bad)
    return float((m[s] > 0).mean() * 100) if s.any() else 0.0


def step2(L, df, bars, kospi, br, today, closed):
    """새 모델 기록 갱신. L = {log, br: {날짜: 비율}}. kospi = 코스피 종가(날짜 색인)"""
    if closed:
        L.setdefault("br", {})[str(today)] = round(br, 1)
    ma = kospi.rolling(120).mean()
    up = {ymd(d): bool(a > b) for d, a, b in zip(kospi.index, kospi, ma)}
    on = lambda d: up.get(d, True) or L.get("br", {}).get(str(d), 50) >= 50  # 비율 기록이 없는 날은 켜진 것으로 본다
    cool = set()
    for p in L["log"]:
        if p.get("q") and p.get("z"):
            continue
        try:
            b = bars(p["t"])
        except Exception:
            continue
        key = np.array([ymd(x) for x in b.index])
        o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
        if p.get("q"):  # 판 뒤 10거래일 동안은 다시 사지 않는다
            if (key > p["q"]).sum() >= COOL2:
                p["z"] = 1
            else:
                cool.add(p["t"])
            continue
        i = np.flatnonzero(key > p["s"])
        if not len(i):
            continue
        if "b" not in p:
            p.update(b=int(key[i[0]]), bp=o[i[0]])
        e = b["close"].astype(float).ewm(span=20, adjust=False).mean().to_numpy()
        fin = len(c) - (0 if closed or key[-1] != today else 1)
        if "x" not in p:
            j0 = np.flatnonzero(key == p["b"])[0]
            for j in range(j0, fin):
                hi = max(p["bp"], c[j0:j + 1].max())
                w = ("손절 -5%" if c[j] <= p["bp"] * .95 else "20일선 이탈" if c[j] < e[j] else "고점에서 -10%" if c[j] <= hi * .9
                     else "+50% 익절" if c[j] >= p["bp"] * 1.5 else "20거래일 경과" if j - j0 >= HOLD2 else "시장 조건 꺼짐" if not on(int(key[j])) else None)
                if w:
                    p.update(x=int(key[j]), w=w)
                    break
        z = np.flatnonzero(key > p["x"]) if "x" in p else []
        last = o[z[0]] if len(z) else c[-1]
        if len(z):
            p.update(q=int(key[z[0]]), qp=o[z[0]])
            cool.add(p["t"])
        p.update(c=float(last), r=round((last * (1 - FEE / 2) / (p["bp"] * (1 + FEE / 2)) - 1) * 100, 1))
    if closed and L.get("day") != today:
        L["day"] = today
        if on(today):
            held = {p["t"] for p in L["log"] if not p.get("q")}
            free = SLOTS2 - sum(1 for p in L["log"] if not p.get("q") and "x" not in p)
            s = df[np.array([isinstance(v, str) and set(v) == {"1"} for v in df["새조건"]], bool)].sort_values("52주고점대비", ascending=False)
            for r in s.to_dict("records"):
                t = str(r["티커"])
                if free <= 0:
                    break
                if t in held or t in cool:
                    continue
                L["log"].append({"t": t, "n": r["종목"], "s": today, "sp": r["종가"]})
                free -= 1
    L["log"] = L["log"][-300:]
    return L


def update2(df, path, risk):
    from collector import closed_flags, fchart

    def bars(code, n=260):
        x = fchart(code, "day", n)
        return x.set_index(pd.to_datetime(x["date"].astype(int).astype(str)))

    try:
        L = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        L = {"log": [], "br": {}, "from": ymd(datetime.now(KST))}
    k = bars("KOSPI", 400)["close"].astype(float)
    today, now = ymd(k.index[-1]), ymd(datetime.now(KST))
    L = step2(L, df, bars, k, breadth60(df, risk), today, today < now or bool(closed_flags("kr", k.index[-1])[0]))
    L["br"] = dict(list(L.get("br", {}).items())[-60:])
    path.write_text(json.dumps(L, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return L
