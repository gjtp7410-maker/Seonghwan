"""
내 투자 스크리너 — 국내주식 / 미국주식 / 코인(USDT)
데이터는 GitHub Actions(collector.py)가 자동으로 data/에 갱신한다.
"""
import json
import urllib.request

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="내 투자 스크리너", page_icon="📈", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:1.2rem;padding-left:.8rem;padding-right:.8rem}"
    "div[data-testid='stHorizontalBlock']{gap:.4rem}</style>",
    unsafe_allow_html=True,
)

RAW = "https://raw.githubusercontent.com/gjtp7410-maker/Seonghwan/main/data/"


@st.cache_data(ttl=600, show_spinner=False)
def load_csv(name: str):
    for src in (RAW + name, f"data/{name}"):
        try:
            return pd.read_csv(src, encoding="utf-8-sig", dtype={"티커": str})
        except Exception:
            continue
    return None


@st.cache_data(ttl=600, show_spinner=False)
def load_meta():
    try:
        with urllib.request.urlopen(RAW + "meta.json", timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        try:
            with open("data/meta.json", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}


# ------------------------- 시장별 설정 -------------------------
MARKETS = {
    "kr": {
        "tab": "🇰🇷 국내주식",
        "text": ["티커", "종목", "시장", "섹터", "주요제품", "업종코드"],
        "presets": {
            "가치주": [("PER", "<=", 10), ("PBR", "<=", 1), ("ROE", ">=", 8)],
            "퀄리티": [("ROE", ">=", 15), ("PER", "<=", 25), ("시총_억", ">=", 1000)],
            "고배당": [("배당률", ">=", 4), ("시총_억", ">=", 1000)],
            "모멘텀": [("수익률3M", ">=", 20), ("시총_억", ">=", 1000)],
            "저PBR": [("PBR", "<=", 0.6), ("ROE", ">=", 5)],
            "과매도": [("RSI14", "<=", 30), ("시총_억", ">=", 500)],
        },
        "default_sort": "시총_억",
    },
    "us": {
        "tab": "🇺🇸 미국주식",
        "text": ["티커", "종목", "섹터", "업종", "국가", "거래소"],
        "presets": {
            "가치주": [("PER", "<=", 15), ("PBR", "<=", 2), ("ROE", ">=", 10)],
            "퀄리티": [("ROE", ">=", 20), ("시총_백만달러", ">=", 2000)],
            "고배당": [("배당률", ">=", 3), ("시총_백만달러", ">=", 2000)],
            "모멘텀": [("수익률12M", ">=", 30), ("200일선이격", ">=", 0), ("시총_백만달러", ">=", 2000)],
            "대형주": [("시총_백만달러", ">=", 10000)],
        },
        "default_sort": "시총_백만달러",
    },
    "crypto": {
        "tab": "₿ 코인(USDT)",
        "text": ["티커", "코인"],
        "presets": {
            "거래대금 상위": [("거래대금_백만USDT", ">=", 10)],
            "과매도": [("RSI14", "<=", 30), ("거래대금_백만USDT", ">=", 1)],
            "과매수": [("RSI14", ">=", 70), ("거래대금_백만USDT", ">=", 1)],
            "상승 추세": [("수익률30D", ">=", 20), ("MA50이격", ">=", 0), ("거래대금_백만USDT", ">=", 1)],
            "고점 대비 급락": [("90일고점대비", "<=", -50), ("거래대금_백만USDT", ">=", 1)],
        },
        "default_sort": "거래대금_백만USDT",
    },
}
OPS = [">=", "<=", ">", "<", "=="]


def screener(key: str, cfg: dict, meta: dict):
    data = load_csv(f"{key}.csv")
    m = meta.get(key, {})
    if data is None or data.empty:
        st.info("데이터를 준비하고 있어요. 첫 자동 수집이 끝나면 여기에 표시돼요.")
        if m.get("error"):
            st.caption(f"최근 오류: {m['error']}")
        return

    cap = f"{m.get('source', '')} · 갱신 {m.get('updated', '-')} · {len(data):,}개"
    if m.get("error"):
        cap += " · ⚠️ 최근 수집 실패(이전 데이터 표시 중)"
    st.caption(cap)

    ss = st.session_state
    rk, mk = f"{key}_rules", f"{key}_metrics"
    ss.setdefault(rk, [])
    ss.setdefault(mk, [])

    # --- 나만의 지표 ---
    df = data.copy()
    with st.expander("🧮 나만의 지표", expanded=bool(ss[mk])):
        st.caption("열 이름으로 수식을 쓰세요. 예: ROE / PER, 수익률30D - 수익률7D")
        for i, mt in enumerate(ss[mk]):
            a, b, c = st.columns([2, 4, 1])
            mt["name"] = a.text_input("이름", mt["name"], key=f"{key}_mn{i}", label_visibility="collapsed")
            mt["expr"] = b.text_input("수식", mt["expr"], key=f"{key}_me{i}", label_visibility="collapsed",
                                      placeholder="예: ROE / PER")
            if c.button("✕", key=f"{key}_md{i}"):
                ss[mk].pop(i)
                st.rerun()
        if st.button("+ 지표 추가", key=f"{key}_madd"):
            ss[mk].append({"name": f"내지표{len(ss[mk]) + 1}", "expr": ""})
            st.rerun()
    for mt in ss[mk]:
        if mt["name"] and mt["expr"]:
            try:
                df[mt["name"]] = pd.to_numeric(df.eval(mt["expr"]), errors="coerce").replace([np.inf, -np.inf], np.nan)
            except Exception as e:
                st.warning(f"'{mt['name']}' 수식 오류: {e}")

    for c in cfg["text"]:
        if c in df:
            df[c] = df[c].astype("string")
    num_cols = [c for c in df.columns if c not in cfg["text"] and pd.api.types.is_numeric_dtype(df[c])]

    # --- 프리셋 ---
    names = list(cfg["presets"]) + ["초기화"]
    cols = st.columns(3)
    for i, n in enumerate(names):
        if cols[i % 3].button(n, key=f"{key}_p{n}", use_container_width=True):
            ss[rk] = [list(r) for r in cfg["presets"].get(n, []) if r[0] in num_cols]
            st.rerun()

    # --- 필터 ---
    with st.expander(f"🔍 필터 조건 ({len(ss[rk])})", expanded=bool(ss[rk])):
        for i, r in enumerate(ss[rk]):
            a, b, c, d = st.columns([3, 2, 3, 1])
            r[0] = a.selectbox("열", num_cols, index=num_cols.index(r[0]) if r[0] in num_cols else 0,
                               key=f"{key}_rc{i}", label_visibility="collapsed")
            r[1] = b.selectbox("연산", OPS, index=OPS.index(r[1]), key=f"{key}_ro{i}", label_visibility="collapsed")
            r[2] = c.number_input("값", value=float(r[2]), key=f"{key}_rv{i}", label_visibility="collapsed")
            if d.button("✕", key=f"{key}_rd{i}"):
                ss[rk].pop(i)
                st.rerun()
        if st.button("+ 조건 추가", key=f"{key}_radd"):
            ss[rk].append([num_cols[0], ">=", 0.0])
            st.rerun()

    out = df
    for col, op, val in ss[rk]:
        if col in out:
            s = out[col]
            mask = {">=": s >= val, "<=": s <= val, ">": s > val, "<": s < val, "==": s == val}[op]
            out = out[mask.fillna(False)]

    q = st.text_input("검색", "", key=f"{key}_q", placeholder="종목명·티커·섹터 검색", label_visibility="collapsed")
    if q:
        hay = out[[c for c in cfg["text"] if c in out]].fillna("").astype(str).agg(" ".join, axis=1)
        out = out[hay.str.contains(q, case=False, regex=False)]

    a, b = st.columns([3, 1])
    opts = num_cols
    di = opts.index(cfg["default_sort"]) if cfg["default_sort"] in opts else 0
    sort_col = a.selectbox("정렬", opts, index=di, key=f"{key}_sort", label_visibility="collapsed")
    asc = b.toggle("오름차순", False, key=f"{key}_asc")
    out = out.sort_values(sort_col, ascending=asc, na_position="last")

    st.markdown(f"**{len(out):,}개** / 전체 {len(df):,}개")
    # 화면에는 이름 다음에 정렬 기준 열이 오도록
    show_cols = [c for c in cfg["text"] if c in out and c not in ("주요제품",)]
    first = list(dict.fromkeys(show_cols[:2] + [sort_col]))
    rest = [c for c in out.columns if c not in first]
    st.dataframe(
        out[first + rest],
        use_container_width=True,
        hide_index=True,
        height=520,
        column_config={c: st.column_config.NumberColumn(format="%.2f") for c in num_cols},
    )
    st.download_button("결과 CSV 다운로드", out.to_csv(index=False).encode("utf-8-sig"),
                       f"screener_{key}.csv", "text/csv", key=f"{key}_dl")


# ------------------------- 화면 -------------------------
st.title("📈 내 투자 스크리너")
meta = load_meta()
tabs = st.tabs([c["tab"] for c in MARKETS.values()])
for tab, (key, cfg) in zip(tabs, MARKETS.items()):
    with tab:
        screener(key, cfg, meta)

st.caption("데이터는 자동으로 갱신돼요(국내 평일 16:40, 미국 매일 06:30, 코인 4시간마다). 참고용이며 투자 권유가 아닙니다.")
