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
# 원인이 이어지는 파생 테마(2026-12-31 사용자 의견): 직접 맞는 업종에서 한 단계만 이어진 것. 이름의 화살표가 까닭이다
T9["통신"] = ["통신장비", "5G(", "광통신", "NI(", "통신"]
TD9 = {"파생 보안(AI→해킹)": ["보안주(물리)", "CCTV"], "파생 원재료(전력·전지→구리·리튬)": ["비철금속", "희귀금속", "리튬", "니켈", "폐배터리"], "파생 전기차 안전": ["전기차 화재", "전기차(충전"], "파생 화면·빛": ["OLED", "LED(", "LED장비", "마이크로 LED"], "파생 건강·장수": ["건강기능식품", "고령화"]}
TD1 = {"파생 포장(유통→택배)": ["골판지"], "파생 여행": ["여행", "항공/저가"], "파생 LNG(조선→보냉)": ["LNG"]}
T9.update(TD9)
T1 = {"유통": ["소매유통", "백화점", "편의점", "홈쇼핑", "면세점", "종합상사", "렌터카", "쿠팡", "마켓컬리"], "해운·조선": ["해운", "조선", "조선기자재"], "물류·수산·물": ["종합 물류", "콜드체인", "수산", "수자원", "주류업"]}
T1.update(TD1)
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
# 최종 모델 (국내 TOP 5와 매매 필터, 2026-12-30 사용자가 확정): 내 조건(9운·1운 빼고 10가지) + 지수 60일선 + 시장 40% + (유명 이론 7가지 중 좋은 수 + 9운·1운 가산점)이 7 이상
# 과거 시험(2017.4~2026.12, 5종목, 신호 날 시총 기준): 연 +32%, 최대 하락 -11%, 25번 매수 13번 손실. 많은 조합 가운데 고른 것이라 실제는 더 낮게 봐야 한다
# 매수: 모두 채운 첫날 다음 거래일 시가에 전체 돈의 20%(5종목까지). 산 값보다 20% 오르면 처음의 절반만큼 더 산다
# 매도: 평균 산 값의 2·3·4배마다 1/4씩. 평균 산 값보다 4% 내리면 절반(한 번만). 종가가 120일선 아래거나, 4% 내리고 일봉 슈퍼트렌드도 매도거나, 10% 내리면 남은 것 모두. 모두 종가로 판단해 다음 거래일 시가에
# 그 전의 '공통점 모델'은 git 기록 57f2faa에 있다
# =========================================================
THEORY4 = ("매물대", "와이코프", "와인스타인", "갠", "캔들", "패턴", "하모닉")
KEYS4 = KEYS + ["지수", "시장폭", "이론수"] + list(THEORY4)
NCOND, NEED4, WIDE, SLOTS = len(KEYS) + 3, 7, 40, 5
# 9운·1운은 필수가 아니라 가산점이다(2026-12-31 사용자 결정): 좋은 이론 수 + 가산점이 7 이상. 근거가 여러 자료에 있는 업종 2점(이론 5가지면 통과), 일부 자료에만 있는 업종 1점(6가지), 나머지 0점(7가지 모두)
# 로봇·자동화와 보안은 괘의 근거는 없지만 AI에서 이어진 파생 테마로 1점. 기준표는 프로젝트의 '현공풍수-공부노트'에 고정했다. 결과를 보고 고치지 않는다
LUCK2 = {"9:AI·반도체", "9:전력·에너지", "9:미디어·콘텐츠", "9:바이오·의료", "9:우주·항공·방산", "9:뷰티·패션", "9:통신", "1:해운·조선", "1:물류·수산·물"}
LUCK1 = {"9:디지털 금융", "9:교육·지식", "1:유통", "9:보안", "9:로봇·자동화"} | {f"9:{k}" for k in TD9} | {f"1:{k}" for k in TD1}
LUCK_U2 = ("의약품", "의료용품")
LUCK_U1 = ("기초 화학", "합성고무", "기타 화학", "화학섬유", "석유 정제", "연료용 가스", "광고업")
STOP4, HARD4, ADD_AT, ADD, CUTS = .04, .10, .20, .5, (1., 2., 3.)  # 손절: 4% 내리면 절반, 4% 내리고 일봉도 매도거나 10% 내리면 모두
LOG4 = 4  # 매도 규칙이 바뀌면 올린다(기록을 새 과거 시험부터 다시 채운다)
RULE = {"fee": FEE, "stop": HARD4, "soft": STOP4, "half": .5, "ma": 120, "trail": None}  # 시장별 매도 규칙(미국·코인은 model.py)
RULE6 = {**RULE, "ma": None, "week": True}  # 보조 모델 2: 이동평균 대신 마감된 주봉 슈퍼트렌드 매도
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


def market(df, risk) -> dict:
    """시장 조건: 지수마다 종가가 60일선 위인지, 위험 종목을 뺀 전 종목 중 60일선 위인 비율(%)"""
    from collector import fchart
    out = {}
    for k in ("KOSPI", "KOSDAQ"):
        try:
            c = fchart(k, "day", 80)["close"].to_numpy(float)
            out[k] = round(float(c[-1] / c[-60:].mean() - 1) * 100, 1)
        except Exception as e:
            print("지수 60일선 실패", k, repr(e)[:120], flush=True)
            out[k] = None
    bad = set((((risk or {}).get("kr") or {}).get("x") or {}))
    x = pd.to_numeric(df["MA60이격"], errors="coerce")[(df["시장"] != "ETF") & ~df["티커"].astype(str).isin(bad)].dropna()
    out["wide"] = round(float((x > 0).mean() * 100), 1) if len(x) else None
    return out


def luck_pt(luck, sector) -> int:
    """9운·1운 가산점: 2, 1, 0"""
    g = set(luck.split("|")) if isinstance(luck, str) else set()
    u = sector if isinstance(sector, str) else ""
    return 2 if g & LUCK2 or u.startswith(LUCK_U2) else 1 if g & LUCK1 or u.startswith(LUCK_U1) else 0


def add4(df, mk) -> pd.DataFrame:
    """'최종조건': 조건 14가지(내 조건 11 + 지수·시장폭·이론수)와 이론 7가지를 1/0/-로 이은 글자. '내조건'이 먼저 있어야 한다. ETF는 비운다"""
    df = df.copy()
    T = [_theory(s) for s in df["이론"]] if "이론" in df else [{}] * len(df)
    f = lambda k, i, v: np.array([np.nan if k not in t else float(t[k][i] == v) for t in T])
    A = np.column_stack([f("매물대", 0, 1), f("와이코프", 1, 2), f("단계", 1, 1), f("갠", 0, 1), f("캔들", 1, 0), f("패턴", 1, 0), f("하모닉", 1, 0)])
    nan = [None] * len(df)
    df["운점"] = [luck_pt(a, b) for a, b in zip(df["운"] if "운" in df else nan, df["업종"] if "업종" in df else nan)]
    n = np.nansum(A, 1) + df["운점"].to_numpy(float)
    li = KEYS.index("운")
    ix = [(mk.get(str(m)) if str(m) in ("KOSPI", "KOSDAQ") else None) for m in df["시장"]]
    ch = lambda x: "-" if x is None or x != x else str(int(x))
    w = mk.get("wide")
    out = []
    for i, my in enumerate(df["내조건"]):
        if not isinstance(my, str):
            out.append(None)
            continue
        out.append(my[:li] + "1" + my[li + 1:] + ch(None if ix[i] is None else ix[i] > 0) + ch(None if w is None else w >= WIDE) + ch(n[i] >= NEED4) + "".join(ch(x) for x in A[i]))
    df["최종조건"] = out
    return df


def met4(v) -> bool:
    return isinstance(v, str) and len(v) == len(KEYS4) and set(v[:NCOND]) == {"1"}


# =========================================================
# 보조 신호 (국내, 참고용, 2026-12-30): 지표 조합 12만 8천 가지를 2022년까지 성적으로 고른 1등. 최종 모델의 일·주·월봉 조건 자리만 아래 6가지로 바꾼 것
# 과거 시험(2017.4~2026.12): 연 +41%, 최대 하락 -22%, 55번 매수 18번 이익. 고르는 데 쓰지 않은 2023~2026년만 보면 연 +38%, -20%
# 매도는 최종 모델과 같다. 알림과 위젯에는 넣지 않는다
# =========================================================
KEYS5 = ["이치모쿠", "UT Bot", "웨이브트렌드", "주봉 슈퍼트렌드", "레인지필터", "월봉 SQZMOM"]
LOG5 = 2
# 보조 모델 2 (2026-12-30): 주봉 레인지필터가 3주 안에 새로 매수 + 월봉 SQZMOM 연초록 + 최종 모델의 나머지 조건. 매도는 120일선 대신 마감된 주봉 슈퍼트렌드가 매도면 모두
# 과거 시험(2017.4~2026.12): 연 +47%, 최대 하락 -29%, 129번 매수 42번 이익. 전체 기간을 보고 고른 것이고 종목을 반만 쓰면 가운데 값 연 +36%, -25%
LOG6 = 2


def aux(d, w, m, st_w, sq_m) -> str:
    """보조 신호 6가지를 KEYS5 순서로 1/0/- : 일봉 이치모쿠가 15일 안에 새로 좋아짐, 일봉 UT Bot이 매도 아님, 일봉 웨이브트렌드 53 초과,
    주봉 슈퍼트렌드 매수, 주봉 레인지필터가 3주 안에 새로 매수, 월봉 SQZMOM이 진초록 아님"""
    from score import BN, SN, ind40
    ch = lambda x: "-" if x is None else str(int(bool(x)))
    col = lambda f: {k: f[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
    a = [None] * 3
    if len(d) >= 60:
        b, s, _, _ = ind40(col(d))
        x = b[-16:, BN.index("이치모쿠")]
        a = [x[-1] and not x.all(), not s[-1, SN.index("UT Bot")], s[-1, SN.index("웨이브트렌드")]]
    rf = None
    if w is not None and len(w) >= 30:
        y = ind40(col(w))[0][:, BN.index("레인지필터")]
        rf = y[-1] and not y[-4]
    ok = lambda v: v is not None and v == v
    return "".join(ch(x) for x in a + [st_w == 1 if ok(st_w) else None, rf, not (ok(sq_m) and sq_m == 1)])


def met5(v, six) -> bool:
    """보조 신호: 6가지와, 최종 모델에서 일·주·월봉 조건 3가지를 뺀 나머지를 모두 채웠는지"""
    return isinstance(v, str) and isinstance(six, str) and six == "1" * len(KEYS5) and len(v) == len(KEYS4) and set(v[3:NCOND]) == {"1"}


def follow(p, key, o, c, fin, R=RULE, ma=None, weak=None, st=None, wk=None):
    """매매 하나를 산 날부터 끝까지 다시 따라간다. key·o·c = 일봉의 날짜(yymmdd)·시가·종가, fin = 종가가 확정된 봉 수.
    R = 매도 규칙, ma = 이동평균(없으면 여기서 계산), weak = 시장이 약해 모두 파는 날, st = 일봉 슈퍼트렌드(1 매수, -1 매도), wk = 마감된 주봉이 매도인 날. 처음 산 돈을 1로 둔다: pa 넣은 돈, go 판 돈, u 남은 수량(지금 가격을 곱하면 돈), av 평균 산 값, act 다음 시가에 할 일"""
    for k in ("b", "bp", "av", "pa", "go", "u", "ad", "ct", "act", "x", "q", "qp", "w", "c", "r", "tl", "hc"):
        p.pop(k, None)
    i = np.flatnonzero(key > p["s"])
    i = i[o[i] > 0]
    if not len(i):
        return p
    i0, hf = int(i[0]), R["fee"] / 2
    bp = float(o[i0])
    u0 = u = (1 - hf) / bp
    pa, go, av, ad, ct, hc, todo = 1., 0., bp / (1 - hf), None, [], None, []
    if ma is None:
        ma = pd.Series(c).rolling(R["ma"]).mean().to_numpy() if R["ma"] else np.full(len(c), np.nan)
    hi = bp
    p.update(b=int(key[i0]), bp=bp)
    for t in range(i0, len(c)):
        if t > i0 and o[t] > 0:
            for a in todo:  # 어제 종가로 정한 일을 오늘 시가에
                if a == "더 사기":
                    pa, u, u0, ad = pa + ADD, u + ADD * (1 - hf) / o[t], u0 + ADD * (1 - hf) / o[t], [int(key[t]), float(o[t])]
                    av = pa / u0
                elif a == "1/4 매도":
                    v = min(u, u0 / 4)
                    go, u = go + v * o[t] * (1 - hf), u - v
                    ct.append([int(key[t]), float(o[t])])
                    if u <= u0 * 1e-6:  # 반 손절 뒤에는 나눠 파는 것만으로 다 팔릴 수 있다
                        p.update(q=int(key[t]), qp=float(o[t]), w="나눠 팔기 끝")
                        u = 0.
                        break
                elif a == "반 손절":
                    v = min(u, u0 * R["half"])
                    go, u, hc = go + v * o[t] * (1 - hf), u - v, [int(key[t]), float(o[t])]
                else:
                    go += u * o[t] * (1 - hf)
                    p.update(q=int(key[t]), qp=float(o[t]), w=a)
                    u = 0.
            todo = []
        if "q" in p or t >= fin:
            break
        g, hi = c[t] / av - 1, max(hi, c[t])
        soft = R.get("soft") and g <= -R["soft"] and (st is None or st[t] != 1)
        out = ("손절" if soft or g <= -R["stop"] else f"{R['ma']}일선 아래" if ma[t] == ma[t] and c[t] < ma[t]
               else f"고점에서 {R['trail'][0]:.0%} 하락" if R["trail"] and hi >= av * (1 + R["trail"][1]) and c[t] <= hi * (1 - R["trail"][0])
               else "시장 약세" if weak is not None and weak[t] else "주봉 매도" if wk is not None and wk[t] else None)
        if out:
            todo = [out]
        else:
            todo = []
            if R.get("half") and hc is None and g <= -R["soft"]:
                todo.append("반 손절")
            if len(ct) < len(CUTS) and g >= CUTS[len(ct)]:
                todo.append("1/4 매도")
            if ad is None and c[t] / bp - 1 >= ADD_AT:
                todo.append("더 사기")
        if out:
            p["x"] = int(key[t])
    last = p.get("qp", float(c[-1]))
    p.update(av=round(av, 2) if av >= 100 else float(f"{av:.6g}"), pa=round(pa, 4), go=round(go, 5), u=float(f"{u:.8g}"), c=float(last), r=round(((go + u * c[-1]) / pa - 1) * 100, 1))
    if ad:
        p["ad"] = ad
    if ct:
        p["ct"] = ct
    if hc:
        p["hc"] = hc
    if R["trail"] and "q" not in p and hi >= av * (1 + R["trail"][1]):
        p["tl"] = float(f"{hi * (1 - R['trail'][0]):.6g}")  # 고점을 따라 올라온 매도선
    if todo and "q" not in p:
        p["act"] = todo
    return p


def step4(L, df, bars, today, closed, on=None, rule=RULE):
    """모델 기록 갱신. on = 조건을 모두 채운 종목(없으면 최종 모델). h=1은 과거 시험의 매매, k=1은 5자리 안에서 산 것"""
    from indicators import supertrend
    for p in L["log"]:
        if p.get("q"):
            continue
        try:
            b = bars(p["t"])
            wk = week_sell(bars(p["t"], 301, "week"), b.index) if rule.get("week") else None
        except Exception:
            continue
        key = np.array([ymd(x) for x in b.index])
        st = supertrend(*(b[k].to_numpy(float) for k in ("high", "low", "close")))[0]
        follow(p, key, b["open"].to_numpy(float), b["close"].to_numpy(float), len(b) - (0 if closed or key[-1] != today else 1), rule, st=st, wk=wk)
    if closed:
        if L.get("day") != today:
            L.update(day=today, pon=L.get("on"))
        s = df[np.array([met4(v) for v in df["최종조건"]], bool) if on is None else on].sort_values(["운점", "RS점수"], ascending=False)
        L["on"] = [str(t) for t in s["티커"]]
        if L["pon"] is None:  # 기록을 시작한 첫날: 전날 상태를 모르므로 오늘 채운 종목은 새 신호로 세지 않는다
            L["pon"] = L["on"]
        have = {p["t"] for p in L["log"] if not p.get("q")}
        room = SLOTS - sum(1 for p in L["log"] if not p.get("q") and p.get("k"))
        for r in s.to_dict("records"):
            t = str(r["티커"])
            if t not in have and t not in L["pon"]:
                L["log"].append({"t": t, "n": r["종목"], "s": today, "sp": r["종가"], "k": int(room > 0)})
                room -= 1
    L["log"] = L["log"][-400:]
    return L


def update4(df, path, on=None, seed="mine4_seed.json", ver=LOG4, rule=RULE):
    from pathlib import Path

    from collector import closed_flags, fchart

    def bars(code, n=900, tf="day"):
        x = fchart(code, tf, n)
        return x.set_index(pd.to_datetime(x["date"].astype(int).astype(str)))

    try:
        L = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        L = {"from": ymd(datetime.now(KST)), "log": []}
    if L.get("v") != ver:  # 처음이거나 매도 규칙이 바뀌면 과거 시험의 매매로 다시 채운다. 실제로 뜬 신호와 어제 상태는 그대로 둔다
        old = json.loads((Path(__file__).parent / seed).read_text(encoding="utf-8"))
        L.update(v=ver, log=old + [p for p in L["log"] if not p.get("h")])
    last = bars("KOSPI", 5).index[-1]
    today, now = ymd(last), ymd(datetime.now(KST))
    L = step4(L, df, bars, today, today < now or bool(closed_flags("kr", last)[0]), on, rule)
    path.write_text(json.dumps(L, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return L


def met6(v, six) -> bool:
    """보조 모델 2: 주봉 레인지필터 새 매수, 월봉 연초록, 그리고 최종 모델에서 일·주봉 조건 2가지를 뺀 나머지"""
    return isinstance(v, str) and isinstance(six, str) and len(six) == len(KEYS5) and len(v) == len(KEYS4) and six[4] == "1" and set(v[2:NCOND]) == {"1"}


def week_sell(w, days):
    """날마다 '지난주까지 마감된 주봉' 슈퍼트렌드가 매도인지. w = 주봉(날짜 인덱스), days = 일봉 날짜"""
    from indicators import supertrend
    T = supertrend(*(w[k].to_numpy(float) for k in ("high", "low", "close")))[0]
    i = np.searchsorted(w.index.to_period("W").asi8, days.to_period("W").asi8, side="left") - 1
    return (i >= 28) & (T[np.maximum(i, 0)] == -1)


def update5(df, path):
    """보조 신호 기록"""
    six = df["보조"] if "보조" in df else [None] * len(df)
    return update4(df, path, np.array([met5(v, x) for v, x in zip(df["최종조건"], six)], bool), "mine5_seed.json", LOG5)


def update6(df, path):
    """보조 모델 2 기록"""
    six = df["보조"] if "보조" in df else [None] * len(df)
    return update4(df, path, np.array([met6(v, x) for v, x in zip(df["최종조건"], six)], bool), "mine6_seed.json", LOG6, RULE6)


def widget(df, mk, log, risk) -> dict:
    """아이폰 위젯이 읽는 top5.json. 카드의 국내 TOP 5(web/index.html의 L·nwHeld)와 같은 종목을 같은 차례로 담는다"""
    bad = set((((risk or {}).get("kr") or {}).get("x") or {}))
    num = lambda v: float(v) if isinstance(v, (int, float, np.number)) and v == v else None
    R = [r for r in df.to_dict("records") if isinstance(r.get("최종조건"), str)]
    allr = {str(r["티커"]): r for r in df.to_dict("records")}
    rs = lambda r: (-(num(r.get("운점")) or 0), -(num(r.get("RS점수")) or 0))
    base = lambda r, k: {"k": k, "t": str(r["티커"]), "n": r["종목"], "p": num(r["종가"])}
    rows = [base(r, "buy") for r in sorted((r for r in R if met4(r["최종조건"]) and str(r["티커"]) not in bad), key=rs)[:5]]
    got = {x["t"] for x in rows}
    for p in sorted((p for p in log if not p.get("q") and p.get("k") and p["t"] in allr and p["t"] not in got), key=lambda p: -p["s"])[:5]:
        r = allr[p["t"]]
        x = {**base(r, "hold"), "s": int(p["s"])}
        if p.get("b") and x["p"]:
            d = num(r.get("MA120이격"))
            x["r"] = round(((p["go"] + p["u"] * x["p"] * (1 - FEE / 2)) / p["pa"] - 1) * 100, 1)
            full = max(p["av"] * (1 - (HARD4 if r.get("ST일") == 1 else STOP4)), x["p"] / (1 + d / 100) if d is not None else 0)
            x["half"] = int(not p.get("hc") and p["av"] * (1 - STOP4) > full)  # 1이면 out은 절반만 파는 선
            x["out"] = round(p["av"] * (1 - STOP4) if x["half"] else full)
            x["act"] = p.get("act") or []
        rows.append(x)
    done = sorted((p for p in log if p.get("q")), key=lambda p: p["s"])[-20:]
    return {"at": datetime.now(KST).isoformat(timespec="seconds"), "mk": mk, "rows": rows, "log": [{"s": int(p["s"]), "r": num(p["r"]), "h": int(bool(p.get("h")))} for p in done]}
