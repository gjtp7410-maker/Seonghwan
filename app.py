"""
내 투자 스크리너 — 국내주식 / 미국주식 / 코인(USDT)

새로고침할 때마다 전 종목 시세를 새로 받는다(live.py).
차트 신호(슈퍼트렌드·SQZ 등)는 GitHub Actions(collector.py)가 모아 둔 값을 쓴다.
화면은 web/index.html.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

import live

ROOT = Path(__file__).parent
RAW = "https://raw.githubusercontent.com/gjtp7410-maker/Seonghwan/main/data/"
KST = timezone(timedelta(hours=9))
KEYS = ("kr", "us", "crypto")


def read_json(name):
    try:
        r = requests.get(RAW + name, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


@st.cache_data(ttl=300, show_spinner=False)
def collected():
    with ThreadPoolExecutor(max_workers=4) as ex:
        *tables, meta = ex.map(read_json, [f"{k}.json" for k in KEYS] + ["meta.json"])
    return {k: pd.DataFrame(t["data"], columns=t["columns"]) for k, t in zip(KEYS, tables)}, meta


# 연달아 누르면 시세 서버가 막을 수 있어 10초 안의 요청은 같은 결과를 쓴다
@st.cache_data(ttl=10, show_spinner=False)
def build():
    tables, meta = collected()

    def one(k):
        m = dict(meta.get(k, {}))
        try:
            df, n = live.merge(k, tables[k], live.FETCH[k]())
            if n < len(df) * 0.5:
                raise RuntimeError(f"시세를 {n}개만 받음")
            m.update(live=datetime.now(KST).strftime("%m-%d %H:%M:%S"), liveRows=n)
        except Exception as e:
            print("실시간 시세 실패", k, repr(e), flush=True)
            df = tables[k]
            m.update(live=None)
        return k, df.to_json(orient="split", index=False, force_ascii=False), m

    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(one, KEYS))
    data = {k: j for k, j, _ in res}
    data["meta"] = json.dumps({k: m for k, _, m in res}, ensure_ascii=False)
    return data


def page(data):
    tags = "".join(f'<script type="application/json" id="data-{k}">{v.replace("<", chr(92) + "u003c")}</script>'
                   for k, v in data.items())
    shim = """<script>{const f=window.fetch;window.fetch=(u,...a)=>{const m=/^data\\/(\\w+)\\.json$/.exec(u);
return m?Promise.resolve(new Response(document.getElementById('data-'+m[1]).textContent)):f(u,...a)}}</script>"""
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    return html.replace('<script type="module">', tags + shim + '<script type="module">', 1)


st.set_page_config(page_title="내 투자 스크리너", page_icon="📈", layout="wide")
st.markdown("""<style>
header[data-testid=stHeader],footer{display:none}
.block-container{padding:.4rem 0 0!important;max-width:none!important}
div[data-testid=stVerticalBlock]{gap:.3rem}
iframe{height:calc(100dvh - 62px)!important;width:100%;display:block}
.stButton{padding:0 12px}
</style>""", unsafe_allow_html=True)
st.button("🔄 시세 새로고침", use_container_width=True)
with st.spinner("최신 시세를 받는 중이에요…"):
    data = build()
if hasattr(st, "iframe"):  # 새 Streamlit
    st.iframe(page(data), height=800)
else:
    import streamlit.components.v1 as components
    components.html(page(data), height=800, scrolling=True)
