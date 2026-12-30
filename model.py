"""미국·코인 최종 모델 (2026-12-30). 국내 최종 모델(mine.py)의 틀을 시장에 맞게 바꾸고 과거 자료로 시험해 정했다
미국  과거 시험 2013.6~2026.12, 5종목: 연 +28%, 최대 하락 -19%, 212번 매수. 종목을 무작위로 반만 쓰면 가운데 값이 연 +16%, -30%라 운이 섞여 있다. 같은 때 SPY는 연 +14%, -34%
코인  9운 이괘(☲: 불·빛·화면·정보·꾸밈·유행·가상)에 맞는 AI, 밈, 게임·NFT, 팬·콘텐츠 코인만 산다. 디파이·스테이블·결제·메인넷·인프라는 뺀다
      과거 시험 2019.1~2026.12, 5종목(상장폐지된 코인 포함): 연 +16%, 최대 하락 -20%, 20번 매수(종목을 반만 쓰면 연 +8%). 같은 규칙으로 모든 코인을 사면 연 +19%, -47%. 비트코인은 연 +38%, -77%
매수: 조건을 모두 채운 종목 중 RS가 높은 순서로, 빈자리(5개)만큼 다음 봉 시가에 20%씩. 20% 오르면 처음의 절반만큼 더 산다
매도: 평균 산 값의 2·3·4배마다 1/4씩. 손절, 이동평균선 이탈, 고점에서 떨어짐(코인은 비트코인 120일선 이탈도)이면 남은 것 모두
미국 신호는 마지막 봉(장중이면 지금 값), 코인 신호는 마지막으로 마감된 일봉(한국 오전 9시 마감)으로 판단한다
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import theory
from indicators import supertrend
from mine import SLOTS, _theory, follow, week_age, ymd

NC = 10  # 앞의 조건 수. 그 뒤에 이론 7가지가 붙는다
M = {
    "us": {"n": 260, "ix": 100, "wide": 40, "need": 3, "week": 16, "rule": {"fee": .001, "stop": .10, "ma": 120, "trail": (.15, .20)}},
    "crypto": {"v": 2, "n": 210, "ix": 120, "wide": 40, "need": 4, "week": 61, "rule": {"fee": .002, "stop": .20, "ma": 60, "trail": (.25, .30)}},
}
K9 = {"AI": {"AI"}, "밈": {"Meme"}, "게임·NFT": {"Gaming", "NFT"}, "팬·콘텐츠": {"fan_token"}}  # 이괘에 맞는 바이낸스 분류
K0 = {"주식 토큰": {"bStocks"}, "스테이블": {"stablecoin"}, "디파이": {"defi"}, "결제": {"Payments"}, "실물자산": {"RWA"}, "저장": {"storage-zone"}, "메인넷": {"Layer1_Layer2", "pos", "mining-zone"}, "인프라": {"Infrastructure"}}
HAND = {"AI": {"RENDER", "RNDR", "AGIX", "OCEAN"}, "팬·콘텐츠": {"THETA", "TFUEL", "HIVE", "STEEM", "MASK", "AUDIO", "EDU", "HOOK"}}  # 분류에 빠져 있는 것
SAME = {"WBTC", "WBETH", "BNSOL"}  # 다른 코인 값을 그대로 따라가는 코인
VAL = ("일봉", "주봉", "돌파", "하루폭", "묶임폭", "MA120", "MA60", "거래대금", "rs")  # '최종값'에 담는 순서


def raw(d, w, key) -> dict:
    """종목 하나의 재료를 글자 하나로: '값,값,…|이론 7가지'. 자료가 짧으면 빈 사전"""
    if key == "crypto" and len(d) and d.index[-1] >= pd.Timestamp.now(tz="UTC").tz_localize(None).normalize():
        d = d.iloc[:-1]
    d = d.dropna(subset=["high", "low", "close"])
    n = len(d)
    if n < M[key]["n"] or w is None or len(w) < 22:
        return {}
    h, l, c, v = (d[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    T, _ = supertrend(h, l, c)
    age = (int(np.argmax(T[::-1] != T[-1])) if (T != T[-1]).any() else n) - 1
    pc = c[-15:-1]
    tr = np.maximum(h[-14:], pc) - np.minimum(l[-14:], pc)
    top = lambda i: c[i - 55:i].max()
    L = (30, 90, 180, 365) if key == "crypto" else (63, 126, 189, 252)
    q = [c[-1] / c[-1 - k] - 1 if n > k else np.nan for k in L]
    W = [2, 1, 1, 1]
    rs = sum(x * k for x, k in zip(q, W) if x == x) / sum(k for x, k in zip(q, W) if x == x)
    val = v if key == "crypto" else c * v  # 코인 거래량은 이미 USDT 금액
    x = [age if T[-1] == 1 else -1, week_age(d, w, M[key]["week"]) if T[-1] == 1 else -1, int(c[-1] > top(n - 1) and c[-2] <= top(n - 2)),
         (tr / c[-14:]).mean() * 100, (c[-15:].max() / c[-15:].min() - 1) * 100, (c[-1] / c[-120:].mean() - 1) * 100, (c[-1] / c[-60:].mean() - 1) * 100,
         np.nanmean(val[-20:]) / 1e6, rs]
    t = _theory(theory.fields(d.tail(500), 365 if key == "crypto" else 252).get("이론"))
    f = lambda k, i, y: "-" if k not in t or t[k][i] != t[k][i] else str(int(t[k][i] == y))
    # 매물대는 판정이 비는 일이 없고, 나머지는 번호로 본다 (mine.add4와 같은 기준)
    th = f("매물대", 0, 1) + f("와이코프", 1, 2) + f("단계", 1, 1) + f("갠", 0, 1) + f("캔들", 1, 0) + f("패턴", 1, 0) + f("하모닉", 1, 0)
    return {"최종값": ",".join(f"{float(y):.5g}" for y in x) + "|" + th}


def coin_kind(b, tags, old=None):
    """코인 종류. 9운에 맞으면 '9:AI|9:밈', 아니면 '0:디파이', 모르면 빈 글자. 바이낸스 분류가 없으면 미리 만든 표(old)를 쓴다"""
    t = set(tags or [])
    k = [n for n, g in K9.items() if t & g or b in HAND.get(n, ())]
    if k:
        return "|".join("9:" + n for n in k)
    return next(("0:" + n for n, g in K0.items() if t & g), None) or old or ""


def _val(df):
    X = np.full((len(df), len(VAL)), np.nan)
    th = [""] * len(df)
    for i, s in enumerate(df["최종값"] if "최종값" in df else []):
        if isinstance(s, str) and "|" in s:
            a, th[i] = s.split("|")
            X[i] = [float(y) for y in a.split(",")]
    return {k: X[:, j] for j, k in enumerate(VAL)}, th


def index_bars(key, n=420):
    """시장 지수의 일봉 종가와, 마지막 봉이 마감됐는지"""
    from collector import BINANCE, closed_flags, get
    if key == "us":
        import yfinance as yf
        s = yf.Ticker("SPY").history(period="2y")["Close"].dropna()
        s.index = s.index.tz_localize(None).normalize()
        return s, bool(closed_flags("us", s.index[-1])[0])
    k = get(f"{BINANCE[0]}/api/v3/klines", params={"symbol": "BTCUSDT", "interval": "1d", "limit": n}).json()
    s = pd.Series([float(x[4]) for x in k], index=pd.to_datetime([x[0] for x in k], unit="ms"))
    return s[s.index < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()], True


def market(df, key, s=None) -> dict:
    """지수가 이동평균선에서 떨어진 정도(%)와, 60일선 위인 종목의 비율(%)"""
    s = index_bars(key)[0] if s is None else s
    k = M[key]["ix"]
    d60 = pd.Series(_val(df)[0]["MA60"], index=df.index)
    if key == "us":
        d60 = d60[pd.to_numeric(df["시총_백만달러"], errors="coerce").rank(ascending=False) <= 3000]
    d60 = d60.dropna()
    return {"ix": round(float(s.iloc[-1] / s.iloc[-k:].mean() - 1) * 100, 1), "wide": round(float((d60 > 0).mean() * 100), 1) if len(d60) else None,
            **({"ix50": round(float(s.iloc[-1] / s.iloc[-50:].mean() - 1) * 100, 1)} if key == "crypto" else {})}


def add(df, key, mk, risk) -> pd.DataFrame:
    """'최종조건'(조건 10가지 + 이론 7가지, 1/0/-)과 '최종RS'(그 시장 안 순위 1~99), 9·1운 분류를 붙인다"""
    df = df.copy()
    X, th = _val(df)
    P = M[key]
    ok = ~np.isnan(X["일봉"])
    rs = (pd.Series(X["rs"]).rank(pct=True) * 98 + 1).round().to_numpy()
    df["최종RS"] = rs
    bad = set((((risk or {}).get(key) or {}).get("x") or {}))
    safe = np.array([str(t) not in bad for t in df["티커"]])
    n = np.array([s.count("1") for s in th])
    D, W = X["일봉"], X["주봉"]
    with np.errstate(invalid="ignore"):
        ma = (X["MA120"] > 0) & (X["MA120"] <= 40)
        tail = [safe, X["하루폭"] < 7, ma, X["묶임폭"] >= 3]
        if key == "us":
            cap = pd.to_numeric(df["시총_백만달러"], errors="coerce").to_numpy(float)
            C = [(D >= 0) & (D <= 14), (W >= 1) & (W <= 15), (cap >= 5000) & (X["거래대금"] >= 10)] + tail
            p = Path(__file__).parent / "luck_us.json"
            G = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            df["운"] = [G.get(str(t)) for t in df["티커"]]
        else:
            here = Path(__file__).parent
            read = lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            G, B = read(here / "luck_crypto.json"), read(Path("data") / "coin_tag.json")
            df["운"] = [coin_kind(str(b), B.get(str(b)), G.get(str(b))) for b in df["코인"]]
            nine = df["운"].str.startswith("9:").to_numpy()
            own = ~df["코인"].astype(str).isin(SAME).to_numpy()
            C = [(D >= 0) & (D <= 1) & (W >= 1) & (W <= 60), nine, (X["거래대금"] >= 1) & own, safe, X["MA120"] > 0, X["묶임폭"] >= 3, np.array([x[:1] == "1" for x in th])]
    ch = lambda v: "-" if v is None else str(int(v))
    ix, wide = mk.get("ix"), mk.get("wide")
    if key == "us":
        m = ch(None if ix is None else ix > 0) + ch(None if wide is None else wide >= P["wide"])
    else:
        m = ch(None if mk.get("ix50") is None else mk["ix50"] > 0) + ch(None if ix is None else ix > 0)
    df["최종조건"] = ["".join(str(int(c[i])) for c in C) + m + str(int(n[i] >= P["need"])) + th[i] if ok[i] else None for i in range(len(df))]
    return df


def met(v) -> bool:
    return isinstance(v, str) and len(v) == NC + 7 and set(v[:NC]) == {"1"}


def step(L, df, bars, today, closed, key, weak):
    """기록 갱신. weak(날짜들) = 시장이 약해 모두 파는 날인지. k=1은 5자리 안에서 산 것, h=1은 과거 시험의 매매"""
    R = M[key]["rule"]
    L["log"] = [p for p in L["log"] if "b" in p or p["s"] != today]  # 같은 날 다시 돌면 새로 고른다
    for p in L["log"]:
        if p.get("q"):
            continue
        try:
            b = bars(p["t"])
        except Exception as e:
            print("일봉 실패", p["t"], repr(e)[:100], flush=True)
            continue
        k = np.array([ymd(x) for x in b.index])
        follow(p, k, b["open"].to_numpy(float), b["close"].to_numpy(float), int((k <= today).sum()) - (0 if closed else 1), R, weak=weak(k))
    if closed:
        L["day"] = today
        s = df[np.array([met(v) for v in df["최종조건"]], bool)].sort_values("최종RS", ascending=False, kind="stable")
        op = [p for p in L["log"] if not p.get("q")]
        have = {p["t"] for p in op}
        room = SLOTS - sum(1 for p in op if "x" not in p)
        nm = "종목" if key == "us" else "코인"
        for r in s.to_dict("records"):
            if room <= 0:
                break
            if str(r["티커"]) in have:
                continue
            L["log"].append({"t": str(r["티커"]), "n": str(r.get(nm) or r["티커"]), "s": today, "sp": r["종가" if key == "us" else "현재가"], "k": 1})
            room -= 1
    L["log"] = L["log"][-400:]
    return L


def update(df, key, path, risk):
    """returns (표, meta에 넣을 기록). 표에는 '최종조건'이 붙는다"""
    from collector import BINANCE, get
    s, closed = index_bars(key)
    mk = market(df, key, s)
    df = add(df, key, mk, risk)
    low = s < s.rolling(120).mean()
    W = {ymd(d): bool(v) for d, v in low.items()}
    weak = (lambda k: np.array([W.get(int(x), False) for x in k])) if key == "crypto" else (lambda k: None)

    def bars(t):
        if key == "us":
            import yfinance as yf
            x = yf.Ticker(t).history(period="5y", auto_adjust=True).rename(columns=str.lower).dropna(subset=["open", "close"])
            x.index = x.index.tz_localize(None).normalize()
            return x
        k = get(f"{BINANCE[0]}/api/v3/klines", params={"symbol": t, "interval": "1d", "limit": 1000}).json()
        return pd.DataFrame({"open": [float(x[1]) for x in k], "close": [float(x[4]) for x in k]}, index=pd.to_datetime([x[0] for x in k], unit="ms"))

    try:
        L = json.loads(path.read_text(encoding="utf-8"))
        if L.get("v") != M[key].get("v"):  # 모델이 바뀌면 기록도 새 모델의 과거 시험부터
            raise ValueError("모델 바뀜")
    except Exception:  # 처음에는 과거 시험의 매매로 채운다
        L = json.loads((Path(__file__).parent / f"model_seed_{key}.json").read_text(encoding="utf-8"))
        L["v"] = M[key].get("v")
        L["from"] = ymd(datetime.now(timezone(timedelta(hours=9))))
    L = step(L, df, bars, ymd(s.index[-1]), closed, key, weak)
    path.write_text(json.dumps(L, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return df, {"from": L["from"], "day": L.get("day"), "mk": mk, "old": L.get("old"), "log": [p for p in L["log"] if not p.get("h") or not p.get("q")] + [p for p in L["log"] if p.get("h") and p.get("q")][-30:]}
