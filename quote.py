"""카드용 빠른 시세 갱신: 수집 데이터(data/)에 현재가를 덮어써 out/에 저장한다. (약 20초)"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import live
import macro
import mine
import model
import themes
import total
import world
from collector import fill_sector, rsi, stock_rule, tidy, week_closed
from indicators import extras, ichi_extras, signals

KST = timezone(timedelta(hours=9))
SRC, OUT = Path("data"), Path("out")
OUT.mkdir(exist_ok=True)
meta = json.loads((SRC / "meta.json").read_text(encoding="utf-8"))


def one(k):
    t = json.loads((SRC / f"{k}.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(t["data"], columns=t["columns"])
    m = dict(meta.get(k, {}))
    if k == "kr" and {"거래대금_억", "거래량비율"} <= set(df):  # 장이 열리면 오늘 거래대금이 다시 0부터 쌓이므로, 덮어쓰기 전에 평소 거래대금을 남긴다
        r = df["거래량비율"].where(df["거래량비율"] > 0)
        df["평균거래대금_억"] = (df["거래대금_억"] / r).fillna(df["거래대금_억"])
    try:
        new, n = live.merge(k, df, live.FETCH[k]())
        if n < len(df) * 0.5:
            raise RuntimeError(f"시세를 {n}개만 받음")
        now = datetime.now(KST)
        df = new
        m.update(live=now.strftime("%m-%d %H:%M"), liveAt=now.isoformat(timespec="seconds"), liveRows=n)
        print(k, n, "/", len(df), flush=True)
    except Exception as e:
        print("실패", k, repr(e), flush=True)
        m.update(live=None, liveError=str(e)[:200])
    if k == "kr":
        df = fill_sector(df)
    try:  # 지금 가격으로 종합 점수를 다시 계산
        df, br = total.add(df, k)
        m.update(tot={"w": dict(zip(total.KEYS, total.W[k])), "br": None if pd.isna(br) else round(br * 100)})
    except Exception as e:
        print("총점 실패", k, repr(e)[:200], flush=True)
    if k == "kr" and "운" in df:  # 지금 가격으로 내 매매 조건을 다시 확인
        try:
            mk = mine.market(df, meta.get("risk"))
            df = mine.add4(mine.add(df, meta.get("risk")), mk)
            m["mk"] = mk
            (OUT / "top5.json").write_text(json.dumps(mine.widget(df, mk, (meta.get("mine4") or {}).get("log") or [], meta.get("risk")), ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        except Exception as e:
            print("내 조건 실패", repr(e)[:200], flush=True)
    if k in model.M and "최종값" in df:  # 미국·코인 최종 모델
        try:
            m["mk"] = mk = model.market(df, k)
            df = model.add(df, k, mk, meta.get("risk"))
        except Exception as e:
            print("최종 모델 실패", k, repr(e)[:200], flush=True)
    df = tidy(df)
    df.to_json(OUT / f"{k}.json", orient="split", index=False, force_ascii=False, double_precision=10)
    return k, m


def index_info(name, tab, s: pd.Series):
    """지수 하나의 최근 250일 종가와 120일선. flat = 지금 가격이 그대로 이어질 때 120일선과 만나는 거래일 수"""
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    ma = s.rolling(120).mean()
    c, now = s.tail(120).tolist(), float(s.iloc[-1])
    flat = None
    if now < ma.iloc[-1]:
        flat = next((n for n in range(1, 120) if (sum(c[n:]) + n * now) / 120 <= now * 1.0005), 120)
    t = s.tail(250)
    dg = 0 if now > 10000 else 2
    return {"name": name, "tab": tab, "now": round(now, 2), "chg": round((now / s.iloc[-2] - 1) * 100, 2),
            "ma": round(float(ma.iloc[-1]), 2), "maUp": bool(ma.iloc[-1] > ma.iloc[-6]), "flat": flat,
            "d": [int(f"{x:%Y%m%d}") for x in t.index], "c": [round(x, dg) for x in t.tolist()],
            "m": [None if pd.isna(x) else round(x, dg) for x in ma.tail(250).tolist()]}


def full_card(mkt, d, w, m) -> dict:
    """지수 카드에 쓸 지표: 종목과 같은 함수로 일·주·월봉 신호, 점수, 파동을 계산한다"""
    c = d["close"].to_numpy(float)
    out = {"RSI14": rsi(c)}
    out.update({f"MA{n}이격": (c[-1] / c[-n:].mean() - 1) * 100 for n in (20, 50, 120, 200) if len(c) >= n})
    wc = week_closed(mkt, d.index[-1])
    for f in (lambda: extras(d), lambda: signals(d, w, m, wc), lambda: ichi_extras(d, w, wc), lambda: stock_rule(mkt, d, w, m)):
        try:
            out.update(f())
        except Exception as e:
            print("지수 지표 실패", repr(e)[:150], flush=True)
    res = {}
    for k, v in out.items():
        if k.startswith("_"):
            continue
        if isinstance(v, str):
            res[k] = v
        elif v is not None and pd.notna(v) and abs(float(v)) != float("inf"):
            res[k] = float(f"{float(v):.7g}")
    return res


def us_index(name, sym):
    """미국 지수: 1년 종가 요약에 종목 카드용 지표(card)를 붙인다. card가 실패해도 요약은 남긴다"""
    import yfinance as yf

    def bars(period, iv):
        t = yf.Ticker(sym)
        x = t.history(period=period, interval=iv)[["High", "Low", "Close", "Volume"]]
        if len(x) and pd.isna(x["Close"].iloc[-1]):  # 장이 끝난 뒤 몇 시간은 마지막 날 종가가 비어 올 때가 있다
            p = float(t.fast_info["lastPrice"])
            print("마지막 종가 채움", sym, iv, x.index[-1].date(), p, flush=True)
            x.iloc[-1, :3] = [np.nanmax([x["High"].iloc[-1], p]), np.nanmin([x["Low"].iloc[-1], p]), p]
        x.index = x.index.tz_localize(None).normalize()
        return x.rename(columns=str.lower).dropna(subset=["high", "low", "close"])

    d = bars("2y", "1d")
    out = index_info(name, "us", d["close"])
    try:
        out["card"] = full_card("us", d, bars("5y", "1wk"), bars("10y", "1mo"))
    except Exception as e:
        print("지수 카드 실패", name, repr(e)[:200], flush=True)
    return out


def indices():

    from collector import BINANCE, fchart, get

    def kr(name, k):
        """실제 지수의 일·주·월봉(장중 고가·저가 포함)으로 요약과 카드 지표를 만든다"""
        d, w, m = (x.set_index(pd.to_datetime(x["date"].astype(int).astype(str)))[["high", "low", "close", "volume"]].astype(float)
                   for x in (fchart(k, "day", 500), fchart(k, "week", 200), fchart(k, "month", 120)))
        out = index_info(name, "kr", d["close"])
        try:
            out["card"] = full_card("kr", d, w, m)
        except Exception as e:
            print("지수 카드 실패", name, repr(e)[:200], flush=True)
        return out

    def btc():
        for b in BINANCE:
            try:
                k = get(f"{b}/api/v3/klines", retries=1, timeout=10,
                        params={"symbol": "BTCUSDT", "interval": "1d", "limit": 400}).json()
                return pd.Series([float(x[4]) for x in k], index=pd.to_datetime([x[0] for x in k], unit="ms"))
            except Exception as e:
                print("BTC", b, repr(e)[:100], flush=True)
        raise RuntimeError("BTC 실패")

    out = []
    for name, f in (("코스피", lambda: kr("코스피", "KOSPI")), ("코스닥", lambda: kr("코스닥", "KOSDAQ")),
                    ("S&P500", lambda: us_index("S&P500", "SPY")), ("비트코인", lambda: index_info("비트코인", "crypto", btc()))):
        try:
            out.append(f())
        except Exception as e:
            print("지수 실패", name, repr(e)[:200], flush=True)
    return out


with ThreadPoolExecutor(max_workers=8) as ex:
    mac, wld = ex.submit(macro.build), ex.submit(world.build)
    idx, ndq, thm = ex.submit(indices), ex.submit(us_index, "나스닥", "^IXIC"), ex.submit(themes.build)
    res = dict(ex.map(one, ("kr", "us", "crypto")))
try:
    res["index"] = idx.result()
    print("지수", [(x["name"], x["d"][-1], x["now"], x["ma"], x["flat"]) for x in res["index"]], flush=True)
except Exception as e:
    print("지수 전체 실패", repr(e), flush=True)
try:  # 나스닥은 매수 규칙의 시장 조건(S&P500)이 아니라 참고용이라 따로 둔다
    res["index2"] = [ndq.result()]
except Exception as e:
    print("나스닥 실패", repr(e)[:200], flush=True)
try:  # 홈 화면: 환율·선물·금리·원자재, 투자자별 매매, 공포·탐욕
    res["mac"] = mac.result()
    print("홈 자료", len(res["mac"]["tiles"]), res["mac"]["flow"], res["mac"]["fg"], flush=True)
except Exception as e:
    print("홈 자료 전체 실패", repr(e)[:300], flush=True)
try:  # 세계에서 돈이 몰리는 테마, 많이 찾는 종목
    res["world"] = wld.result()
    print("세계 테마", [(x["n"], x["s"]) for x in res["world"].get("list", [])][:8], "검색", (res["world"].get("hot") or [])[:3], flush=True)
except Exception as e:
    print("세계 테마 전체 실패", repr(e)[:300], flush=True)
try:
    res["themes"] = thm.result()
except Exception as e:  # 실패하면 수집 때 만든 순위를 그대로 쓴다
    print("테마 실패", repr(e)[:300], flush=True)
    if meta.get("themes"):
        res["themes"] = meta["themes"]
if meta.get("mine"):  # 내 매매 조건의 신호 기록
    res["mine"] = meta["mine"]
    for k in ("mine5", "mine6", "mine7"):  # 보조 모델 1·2와 BNF매매의 기록
        if meta.get(k):
            res[k] = meta[k]
    res["mine4"] = {**(meta.get("mine4") or {}), **({"mk": res["kr"]["mk"]} if res.get("kr", {}).get("mk") else {})}
if meta.get("model"):  # 미국·코인 최종 모델의 기록
    res["model"] = meta["model"]
if meta.get("fwd"):  # 고정한 세 모델의 2027년 실제 성적
    res["fwd"] = meta["fwd"]
if meta.get("nth"):  # 세부 테마 순위
    res["nth"] = meta["nth"]
if meta.get("risk"):  # 회색으로 표시할 위험 종목
    res["risk"] = meta["risk"]
for k in ("kr", "us", "crypto"):  # 보유 탭용 고점 기록은 그대로 전달
    f = SRC / f"peaks_{k}.json"
    if f.exists():
        (OUT / f.name).write_bytes(f.read_bytes())
(OUT / "meta.json").write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
raise SystemExit(0 if any(m.get("live") for m in res.values() if isinstance(m, dict)) else 1)
