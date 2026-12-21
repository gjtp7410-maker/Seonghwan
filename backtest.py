"""
전략 백테스트: 슈퍼트렌드(일·주·월) + SQZMOM 연한초록 매수

  python backtest.py            # 국내 300 / 미국 500 / 코인 100
  python backtest.py kr         # 국내만

규칙 (모두 봉 마감 기준, 다음 봉 시가 체결)
- 현재 전략 A : 일봉 ST 매수 & 직전 완성 주봉 ST 매수 & 직전 완성 월봉 ST 매수 & 일봉 SQZ 연한초록
               → 이 조건이 새로 성립한 날 다음 날 시가 매수
- 보완안 B   : A 조건 + 일봉 스퀴즈가 최근 3봉 안에 해제됨
- 청산       : (일) 일봉 ST가 매도로 바뀐 다음 날 시가 / (주) 완성 주봉 ST가 매도로 바뀐 주 첫 거래일 시가
비교 기준: 같은 종목·같은 보유기간을 아무 날이나 샀을 때의 평균 수익 (종목 선택 편향을 상쇄)
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from collector import BINANCE, fchart, get, log
from indicators import LIME, sqzmom, supertrend

OUT = Path(__file__).parent / "backtest"
OUT.mkdir(exist_ok=True)
FEE = {"kr": 0.0025, "us": 0.001, "crypto": 0.002}  # 왕복 비용(세금·수수료·슬리피지 근사)
AGG = {"open": "first", "high": "max", "low": "min", "close": "last"}


def load_table(key):
    j = json.loads((Path(__file__).parent / "data" / f"{key}.json").read_text(encoding="utf-8"))
    return pd.DataFrame(j["data"], columns=j["columns"])


# ---------------- 데이터 ----------------
def hist_kr(n):
    t = load_table("kr").sort_values("시총_억", ascending=False)
    codes = t["티커"].astype(str).str.zfill(6).head(n).tolist()

    def f(c):
        try:
            d = fchart(c, "day", 2600)
            d.index = pd.to_datetime(d["date"].astype("int64").astype(str), format="%Y%m%d")
            return c, d[["open", "high", "low", "close"]]
        except Exception:
            return c, None

    with ThreadPoolExecutor(max_workers=8) as ex:
        return {c: d for c, d in ex.map(f, codes) if d is not None and len(d) > 300}


def hist_us(n):
    import yfinance as yf

    t = load_table("us").sort_values("시총_백만달러", ascending=False)
    tick = t["티커"].head(n).tolist()
    out = {}
    for i in range(0, len(tick), 100):
        ch = tick[i:i + 100]
        for a in range(3):
            try:
                data = yf.download(ch, period="10y", interval="1d", group_by="ticker",
                                   auto_adjust=True, threads=True, progress=False)
                for s in ch:
                    if s in data.columns.get_level_values(0):
                        x = data[s][["Open", "High", "Low", "Close"]].dropna()
                        if len(x) > 300:
                            out[s] = x.rename(columns=str.lower)
                break
            except Exception as e:
                log("  재시도", e)
                time.sleep(10)
        time.sleep(1)
    return out


def hist_crypto(n):
    t = load_table("crypto").sort_values("거래대금_백만USDT", ascending=False)
    syms = t["티커"].head(n).tolist()
    base = None
    for b in BINANCE:
        try:
            get(f"{b}/api/v3/ping")
            base = b
            break
        except Exception:
            pass

    def f(s):
        try:
            rows, end = [], None
            for _ in range(6):
                p = {"symbol": s, "interval": "1d", "limit": 1000}
                if end:
                    p["endTime"] = end
                k = get(f"{base}/api/v3/klines", params=p).json()
                if not k:
                    break
                rows = k + rows
                end = k[0][0] - 1
                if len(k) < 1000:
                    break
            d = pd.DataFrame({"open": [float(x[1]) for x in rows], "high": [float(x[2]) for x in rows],
                              "low": [float(x[3]) for x in rows], "close": [float(x[4]) for x in rows]},
                             index=pd.to_datetime([x[0] for x in rows], unit="ms"))
            return s, d[~d.index.duplicated()]
        except Exception:
            return s, None

    with ThreadPoolExecutor(max_workers=6) as ex:
        return {s: d for s, d in ex.map(f, syms) if d is not None and len(d) > 300}


# ---------------- 시뮬레이션 ----------------
def htf_state(d, rule, period):
    """각 일자에 대해 '직전에 완성된' 상위 봉의 ST 상태, 그리고 진행 중 봉으로 본 거짓 신호 통계"""
    X = d.resample(rule).agg(AGG).dropna()
    tr, line = supertrend(X["high"].to_numpy(), X["low"].to_numpy(), X["close"].to_numpy())
    s = pd.Series(tr, index=X.index)
    labels = d.index.to_period(period).end_time.normalize()
    prev_done = s.shift(1).reindex(labels).to_numpy()
    # 리페인팅: 직전 완성봉이 매도(-1)인 기간 중, 기간 안 어느 날 종가가 직전 선을 넘었는데(진행 중 매수 표시)
    # 기간 마감 종가로는 매수 전환이 안 된 경우
    ln = pd.Series(line, index=X.index).shift(1).reindex(labels).to_numpy()
    tp = s.shift(1).reindex(labels).to_numpy()
    cross = (tp == -1) & (d["close"].to_numpy() > ln)
    g = pd.DataFrame({"lab": labels, "cross": cross}).groupby("lab")["cross"].any()
    final_flip = (s.shift(1) == -1) & (s == 1)
    g = g[g.index.isin(s.index)]
    intraperiod = int(g.sum())
    false_sig = int((g & ~final_flip.reindex(g.index).fillna(False)).sum())
    return prev_done, (intraperiod, false_sig)


def simulate(sym, d, mkt):
    d = d.sort_index()
    d = d[~d.index.duplicated()]
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    N = len(c)
    stD, _ = supertrend(h, l, c)
    _, col, on, _ = sqzmom(h, l, c)
    wrule, wper = ("W-SUN", "W-SUN") if mkt == "crypto" else ("W-FRI", "W-FRI")
    wk, rp_w = htf_state(d, wrule, wper)
    mo, rp_m = htf_state(d, "ME", "M")

    condA = (stD == 1) & (wk == 1) & (mo == 1) & (col == LIME)
    on_s = pd.Series(on)
    recent_rel = (~on) & (on_s.shift(1, fill_value=False) | on_s.shift(2, fill_value=False) |
                          on_s.shift(3, fill_value=False)).to_numpy()
    condB = condA & recent_rel
    ev = lambda cnd: cnd & ~np.r_[False, cnd[:-1]]
    events = {"A": ev(condA), "B": ev(condB)}
    fee = FEE[mkt]

    # 같은 종목·같은 보유기간 무작위 진입 기준선
    cache = {}

    def base(k):
        if k not in cache:
            cache[k] = np.nanmean(o[k:] / o[:-k] - 1) - fee if 0 < k < N else np.nan
        return cache[k]

    trades = []
    for name, evt, exit_mode in (("현재전략·일봉청산", events["A"], "d"), ("현재전략·주봉청산", events["A"], "w"),
                                 ("보완안·일봉청산", events["B"], "d")):
        i = 0
        while i < N - 1:
            if not evt[i]:
                i += 1
                continue
            e = i + 1
            x = None
            for j in range(e, N - 1):
                if exit_mode == "d" and stD[j] == -1:
                    x = j + 1
                    break
                if exit_mode == "w" and wk[j] == -1:
                    x = j
                    break
            closed = x is not None
            x = x if closed else N - 1
            px_out = o[x] if closed else c[x]
            k = max(x - e, 1)
            r = px_out / o[e] - 1 - fee
            lo = np.min(l[max(0, e - 60):e]) if e > 0 else np.nan
            trades.append({
                "전략": name, "시장": mkt, "종목": sym, "진입일": str(d.index[e].date()), "보유일": k,
                "수익률": r, "기준선": base(k), "진입시_60일저점대비": o[e] / lo - 1 if lo > 0 else np.nan,
                "청산완료": closed, "연도": d.index[e].year,
            })
            i = x
    return trades, rp_w, rp_m, N


def stats(t: pd.DataFrame):
    if t.empty:
        return {"거래수": 0}
    r = t["수익률"]
    w, ls = r[r > 0], r[r <= 0]
    return {
        "거래수": int(len(t)),
        "승률%": round(len(w) / len(r) * 100, 1),
        "평균수익%": round(r.mean() * 100, 2),
        "중앙값%": round(r.median() * 100, 2),
        "평균이익%": round(w.mean() * 100, 2) if len(w) else None,
        "평균손실%": round(ls.mean() * 100, 2) if len(ls) else None,
        "손익비": round(w.mean() / abs(ls.mean()), 2) if len(w) and len(ls) and ls.mean() != 0 else None,
        "프로핏팩터": round(w.sum() / abs(ls.sum()), 2) if len(ls) and ls.sum() != 0 else None,
        "최악%": round(r.min() * 100, 1),
        "-20%이하비율%": round((r <= -0.2).mean() * 100, 1),
        "평균보유일": round(t["보유일"].mean(), 1),
        "기준선평균%": round(t["기준선"].mean() * 100, 2),
        "초과수익%": round((r - t["기준선"]).mean() * 100, 2),
        "진입시_60일저점대비_중앙값%": round(t["진입시_60일저점대비"].median() * 100, 1),
    }


def main(mkts):
    N = {"kr": 300, "us": 500, "crypto": 100}
    loaders = {"kr": hist_kr, "us": hist_us, "crypto": hist_crypto}
    all_trades, rep = [], {}
    for m in mkts:
        log(f"▶ {m} 데이터")
        H = loaders[m](N[m])
        log(f"  {len(H)}개 종목")
        rpw = [0, 0]
        rpm = [0, 0]
        days = 0
        for s, d in H.items():
            try:
                tr, a, b, n = simulate(s, d, m)
                all_trades += tr
                rpw[0] += a[0]; rpw[1] += a[1]; rpm[0] += b[0]; rpm[1] += b[1]; days += n
            except Exception as e:
                log("  실패", s, e)
        rep[m] = {"종목수": len(H), "평균기간(년)": round(days / max(len(H), 1) / (365 if m == "crypto" else 250), 1),
                  "주봉_진행중매수표시_횟수": rpw[0], "주봉_그중_마감때사라짐%": round(rpw[1] / max(rpw[0], 1) * 100, 1),
                  "월봉_진행중매수표시_횟수": rpm[0], "월봉_그중_마감때사라짐%": round(rpm[1] / max(rpm[0], 1) * 100, 1)}
    T = pd.DataFrame(all_trades)
    res = {"설명": __doc__.strip(), "시장": rep, "결과": {}, "연도별": {}}
    for (m, name), g in T.groupby(["시장", "전략"]):
        res["결과"].setdefault(m, {})[name] = stats(g)
        y = g.groupby("연도")["수익률"].agg(["count", "mean"])
        res["연도별"].setdefault(m, {})[name] = {int(k): [int(v["count"]), round(v["mean"] * 100, 2)] for k, v in y.iterrows()}
    (OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    T.to_csv(OUT / "trades.csv", index=False, encoding="utf-8-sig")
    log("완료", json.dumps(res["결과"], ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a in ("kr", "us", "crypto")] or ["kr", "us", "crypto"])
