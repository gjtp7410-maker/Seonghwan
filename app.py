"""
내 투자 스크리너 (Streamlit + 야후 파이낸스)
실행:  pip install -r requirements.txt
       streamlit run app.py
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="내 투자 스크리너", layout="wide")

# ---------------- 종목 유니버스 ----------------
KR = {
    "005930.KS": "삼성전자", "000660.KS": "SK하이닉스", "373220.KS": "LG에너지솔루션",
    "207940.KS": "삼성바이오로직스", "005380.KS": "현대차", "000270.KS": "기아",
    "068270.KS": "셀트리온", "035420.KS": "NAVER", "035720.KS": "카카오",
    "105560.KS": "KB금융", "055550.KS": "신한지주", "086790.KS": "하나금융지주",
    "316140.KS": "우리금융지주", "005490.KS": "POSCO홀딩스", "051910.KS": "LG화학",
    "006400.KS": "삼성SDI", "012330.KS": "현대모비스", "028260.KS": "삼성물산",
    "066570.KS": "LG전자", "003550.KS": "LG", "017670.KS": "SK텔레콤",
    "030200.KS": "KT", "033780.KS": "KT&G", "015760.KS": "한국전력",
    "096770.KS": "SK이노베이션", "034730.KS": "SK", "018260.KS": "삼성SDS",
    "011200.KS": "HMM", "010130.KS": "고려아연", "009150.KS": "삼성전기",
    "247540.KQ": "에코프로비엠", "086520.KQ": "에코프로", "196170.KQ": "알테오젠",
    "028300.KQ": "HLB",
}
US = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "BRK-B", "JPM", "V",
      "MA", "UNH", "JNJ", "PG", "XOM", "CVX", "KO", "PEP", "COST", "WMT", "HD",
      "AVGO", "ORCL", "ADBE", "CRM", "NFLX", "AMD", "INTC", "QCOM", "TXN",
      "BAC", "WFC", "MRK", "ABBV", "PFE", "LLY", "MCD", "NKE", "DIS", "T"]


def pct(x):
    return x * 100 if isinstance(x, (int, float)) and x is not None else np.nan


def num(x):
    return float(x) if isinstance(x, (int, float)) and x is not None else np.nan


def fetch_one(ticker: str) -> dict:
    """야후 파이낸스에서 한 종목의 지표를 가져온다. 실패하면 빈 값."""
    for attempt in range(3):
        try:
            info = yf.Ticker(ticker).info or {}
            name = KR.get(ticker) or info.get("shortName") or ticker
            return {
                "티커": ticker,
                "종목": name,
                "섹터": info.get("sector", ""),
                "통화": info.get("currency", ""),
                "현재가": num(info.get("currentPrice") or info.get("regularMarketPrice")),
                "시총_억": num(info.get("marketCap")) / 1e8 if info.get("marketCap") else np.nan,
                "PER": num(info.get("trailingPE")),
                "선행PER": num(info.get("forwardPE")),
                "PBR": num(info.get("priceToBook")),
                "ROE": pct(info.get("returnOnEquity")),
                "ROA": pct(info.get("returnOnAssets")),
                "영업이익률": pct(info.get("operatingMargins")),
                "순이익률": pct(info.get("profitMargins")),
                "매출성장": pct(info.get("revenueGrowth")),
                "이익성장": pct(info.get("earningsGrowth")),
                "부채비율": num(info.get("debtToEquity")),
                "배당률": pct(info.get("trailingAnnualDividendYield")),
                "베타": num(info.get("beta")),
                "수익률12M": pct(info.get("52WeekChange")),
            }
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return {"티커": ticker, "종목": KR.get(ticker, ticker)}


@st.cache_data(ttl=60 * 60, show_spinner=False)  # 1시간 캐시
def load(tickers: tuple) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(fetch_one, tickers))
    df = pd.DataFrame(rows)
    df["갱신시각"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    return df


# ---------------- 사이드바: 데이터 ----------------
st.sidebar.header("① 종목 선택")
universe = st.sidebar.radio("유니버스", ["한국 대형주", "미국 대형주", "직접 입력"])
if universe == "한국 대형주":
    tickers = list(KR)
elif universe == "미국 대형주":
    tickers = US
else:
    raw = st.sidebar.text_area(
        "티커 (쉼표/줄바꿈 구분)",
        "005930.KS, 000660.KS, AAPL, MSFT",
        help="코스피는 .KS, 코스닥은 .KQ를 붙여요. 예: 005930.KS",
    )
    tickers = [t.strip().upper() for t in raw.replace("\n", ",").split(",") if t.strip()]

if st.sidebar.button("🔄 최신 데이터로 새로고침"):
    load.clear()

with st.spinner(f"야후 파이낸스에서 {len(tickers)}개 종목을 불러오는 중..."):
    data = load(tuple(tickers))

NUM_COLS = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]

# ---------------- 나만의 지표 ----------------
st.sidebar.header("② 나만의 지표")
st.sidebar.caption("열 이름으로 수식을 쓰세요. 예: ROE / PER")
if "metrics" not in st.session_state:
    st.session_state.metrics = [{"name": "ROE_PER", "expr": "ROE / PER"}]

df = data.copy()
for i, m in enumerate(st.session_state.metrics):
    c1, c2, c3 = st.sidebar.columns([2, 3, 1])
    m["name"] = c1.text_input("이름", m["name"], key=f"mn{i}", label_visibility="collapsed")
    m["expr"] = c2.text_input("수식", m["expr"], key=f"me{i}", label_visibility="collapsed")
    if c3.button("✕", key=f"md{i}"):
        st.session_state.metrics.pop(i)
        st.rerun()
    if m["name"] and m["expr"]:
        try:
            df[m["name"]] = pd.to_numeric(df.eval(m["expr"]), errors="coerce").replace([np.inf, -np.inf], np.nan)
        except Exception as e:
            st.sidebar.error(f"{m['name']}: 수식 오류 ({e})")
if st.sidebar.button("+ 지표 추가"):
    st.session_state.metrics.append({"name": f"지표{len(st.session_state.metrics)+1}", "expr": ""})
    st.rerun()

num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

# ---------------- 프리셋 & 필터 ----------------
PRESETS = {
    "가치주": [("PER", "<=", 12.0), ("PBR", "<=", 1.2), ("ROE", ">=", 8.0)],
    "퀄리티": [("ROE", ">=", 15.0), ("영업이익률", ">=", 10.0), ("부채비율", "<=", 100.0)],
    "고배당": [("배당률", ">=", 3.0), ("부채비율", "<=", 150.0)],
    "성장주": [("매출성장", ">=", 20.0), ("영업이익률", ">=", 5.0)],
}
st.title("내 투자 스크리너")
st.caption(f"데이터: 야후 파이낸스 · 갱신 {data['갱신시각'].iloc[0]} · 참고용이며 투자 권유가 아닙니다.")

if "rules" not in st.session_state:
    st.session_state.rules = []

pc = st.columns(len(PRESETS) + 1)
for col, (name, rules) in zip(pc, PRESETS.items()):
    if col.button(name, use_container_width=True):
        st.session_state.rules = [list(r) for r in rules]
        st.rerun()
if pc[-1].button("초기화", use_container_width=True):
    st.session_state.rules = []
    st.rerun()

with st.expander("필터 조건", expanded=True):
    OPS = [">=", "<=", ">", "<", "=="]
    for i, r in enumerate(st.session_state.rules):
        a, b, c, d = st.columns([3, 1, 2, 1])
        r[0] = a.selectbox("열", num_cols, index=num_cols.index(r[0]) if r[0] in num_cols else 0,
                           key=f"rc{i}", label_visibility="collapsed")
        r[1] = b.selectbox("연산", OPS, index=OPS.index(r[1]), key=f"ro{i}", label_visibility="collapsed")
        r[2] = c.number_input("값", value=float(r[2]), key=f"rv{i}", label_visibility="collapsed")
        if d.button("✕", key=f"rd{i}"):
            st.session_state.rules.pop(i)
            st.rerun()
    if st.button("+ 조건 추가"):
        st.session_state.rules.append([num_cols[0], ">=", 0.0])
        st.rerun()

out = df.copy()
for col, op, val in st.session_state.rules:
    if col in out:
        s = out[col]
        mask = {">=": s >= val, "<=": s <= val, ">": s > val, "<": s < val, "==": s == val}[op]
        out = out[mask.fillna(False)]

q = st.text_input("종목·섹터 검색", "")
if q:
    out = out[out["종목"].astype(str).str.contains(q, case=False) | out["섹터"].astype(str).str.contains(q, case=False)]

s1, s2 = st.columns([3, 1])
sort_col = s1.selectbox("정렬 기준", ["(없음)"] + num_cols)
asc = s2.toggle("오름차순", False)
if sort_col != "(없음)":
    out = out.sort_values(sort_col, ascending=asc, na_position="last")

st.subheader(f"{len(out)}개 종목 / 전체 {len(df)}개")
show = out.drop(columns=["갱신시각"])
st.dataframe(show, use_container_width=True, hide_index=True,
             column_config={c: st.column_config.NumberColumn(format="%.2f") for c in num_cols})

st.download_button("결과 CSV 다운로드", show.to_csv(index=False).encode("utf-8-sig"),
                   "screener_result.csv", "text/csv")
