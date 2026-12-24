"""카드용 빠른 시세 갱신: 수집 데이터(data/)에 현재가를 덮어써 out/에 저장한다. (약 20초)"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import live
import themes
from collector import fill_sector, tidy

KST = timezone(timedelta(hours=9))
SRC, OUT = Path("data"), Path("out")
OUT.mkdir(exist_ok=True)
meta = json.loads((SRC / "meta.json").read_text(encoding="utf-8"))


def one(k):
    t = json.loads((SRC / f"{k}.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(t["data"], columns=t["columns"])
    m = dict(meta.get(k, {}))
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


def indices():
    import yfinance as yf

    from collector import BINANCE, fchart, get

    def kr(k):
        x = fchart(k, "day", 400)
        return pd.Series(x["close"].to_numpy(float), index=pd.to_datetime(x["date"].astype(int).astype(str)))

    def spy():
        x = yf.Ticker("SPY").history(period="2y")["Close"]
        x.index = x.index.tz_localize(None).normalize()
        return x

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
    for name, tab, f in (("코스피", "kr", lambda: kr("KOSPI")), ("코스닥", "kr", lambda: kr("KOSDAQ")),
                         ("S&P500", "us", spy), ("비트코인", "crypto", btc)):
        try:
            out.append(index_info(name, tab, f()))
        except Exception as e:
            print("지수 실패", name, repr(e)[:200], flush=True)
    return out


with ThreadPoolExecutor(max_workers=5) as ex:
    idx, thm = ex.submit(indices), ex.submit(themes.build)
    res = dict(ex.map(one, ("kr", "us", "crypto")))
try:
    res["index"] = idx.result()
    print("지수", [(x["name"], x["d"][-1], x["now"], x["ma"], x["flat"]) for x in res["index"]], flush=True)
except Exception as e:
    print("지수 전체 실패", repr(e), flush=True)
try:
    res["themes"] = thm.result()
except Exception as e:  # 실패하면 수집 때 만든 순위를 그대로 쓴다
    print("테마 실패", repr(e)[:300], flush=True)
    if meta.get("themes"):
        res["themes"] = meta["themes"]
if meta.get("risk"):  # 회색으로 표시할 위험 종목
    res["risk"] = meta["risk"]
for k in ("kr", "us", "crypto"):  # 보유 탭용 고점 기록은 그대로 전달
    f = SRC / f"peaks_{k}.json"
    if f.exists():
        (OUT / f.name).write_bytes(f.read_bytes())
(OUT / "meta.json").write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
raise SystemExit(0 if any(m.get("live") for m in res.values() if isinstance(m, dict)) else 1)
