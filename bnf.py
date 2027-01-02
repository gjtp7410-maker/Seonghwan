"""BNF매매 (국내, 참고용, 2027-01-02): 이격도 매매법 영상(youtu.be/hLDk0K0J1JE)의 규칙에 9운·1운 업종과 손절 폭 조건을 더한 것.
지켜보기: 같은 하락(MACD 막대가 0 아래인 구간) 안에 종가가 25일선의 80% 아래인 날과 RSI(14) 30 아래인 날이 있었다
사기: 막대가 0 위로 올라온 날 신호 → 다음 거래일 시가. 손절 폭(신호 종가에서 그 하락의 최저가까지)이 10~25%, 9운·1운 업종, 20일 평균 거래대금 10억 이상, 위험 종목 아님
팔기: 목표 = 신호 종가 + 손절 폭의 2배(장중에 닿으면 그 값), 손절 = 종가가 최저가 아래면 다음 거래일 시가
크기: 전체 돈의 20%, 손절 폭이 10%보다 넓으면 그만큼 적게. 최대 5종목, 많으면 25일선에서 더 멀어졌던 순
과거 시험(2017.4~2026.12): 연 +16.4%, 최대 하락 -34.3%, 233번 중 51% 이익. 4,480가지 가운데 전체 기간을 보고 고른 값이고, 종목을 반만 쓰면 가운데 값 연 +6.2%, -37.3%
알림·위젯·자동 주문에는 쓰지 않는다"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

KST, C, VER, SLOTS, START = timezone(timedelta(hours=9)), .0015, 1, 5, 261230  # START부터 뜬 신호로 실제 성적을 쌓는다
KEYS = ["이격도", "RSI", "막대", "손절폭", "운", "거래대금", "위험"]


def lines(d):
    """일봉 → 이격도(종가/25일선), RSI 14, MACD 막대(12·26·9)"""
    c = d["close"].astype(float)
    x = c.diff()
    up, dn = x.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-x.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return (c / c.rolling(25).mean()).to_numpy(), (100 - 100 / (1 + up / dn)).to_numpy(), (m - m.ewm(span=9, adjust=False).mean()).to_numpy()


def state(d):
    """지금 하락(또는 방금 끝난 하락)의 상태: 'w|s,이격도 최저,RSI 최저,최저가,막대,신호 종가,거래대금(억),전에 멈춘 가격'
    w = 막대가 아직 0 아래(막대 칸 = 가장 길었을 때보다 줄어든 %), s = 0 위로 올라옴(막대 칸 = 올라온 지 며칠째, 0이면 오늘)"""
    d = d[(d["high"] > 0) & (d["volume"] > 0)]
    if len(d) < 61:
        return None
    dv, rs, hs = lines(d)
    c, l = d["close"].to_numpy(float), d["low"].to_numpy(float)
    n = len(c)
    e = n - 1
    if hs[-1] > 0:
        while e > 0 and hs[e] > 0:
            e -= 1
        if e < 59:
            return None
        e += 1  # 처음 0 위로 올라온 날
    a = e - 1 if hs[-1] > 0 else e
    while a > 60 and hs[a - 1] <= 0:
        a -= 1
    y = c[max(1, a - 25):] / c[max(0, a - 26):-1]
    if ((y < .68) | (y > 1.32)).any():  # 하루 제한폭(30%)을 넘게 바뀐 값: 감자·분할이 아직 반영되지 않았거나 새로 상장한 종목
        return None
    mdv, mrs, lo = np.nanmin(dv[a:e + 1]), np.nanmin(rs[a:e + 1]), l[a:e + 1].min()
    tv = (d["close"] * d["volume"]).tail(20 + n - 1 - e).head(20).mean() / 1e8
    piv = [l[t] for t in range(max(10, a - 250), a - 20) if l[t] == l[t - 10:t + 11].min()]
    sup = int(any(abs(lo / x - 1) <= .05 for x in piv))
    k = n - 1 - e if hs[-1] > 0 else max(0, round((1 - hs[-1] / min(hs[a:e + 1].min(), -1e-9)) * 100))
    return f"{'s' if hs[-1] > 0 else 'w'},{mdv * 100:.1f},{mrs:.1f},{lo:g},{k},{c[e]:g},{tv:.1f},{sup}"


def lucky(v) -> bool:
    """9운·1운 업종인지. 2027-01-03에 더한 두 묶음은 이 방법의 승률을 떨어뜨려(51% → 50%, 연 16.4% → 15.2%) 여기서는 세지 않는다"""
    return isinstance(v, str) and any(x not in ("9:소방·안전", "9:정신·뇌") for x in v.split("|"))


def add(df, risk):
    """종목마다 'BNF' = 상태 + '|' + KEYS 순서의 1/0. 막대는 오늘 새로 0 위로 올라왔을 때만 1. ETF는 비운다"""
    df = df.copy()
    bad = set((((risk or {}).get("kr") or {}).get("x") or {}))
    out = []
    for r in df[["티커", "시장", "종가", "운", "_bnf"]].to_dict("records"):
        s = r["_bnf"]
        if not isinstance(s, str) or r["시장"] == "ETF":
            out.append(None)
            continue
        q, mdv, mrs, lo, k, px, tv, _ = s.split(",")
        p = float(px) if q == "s" else float(r["종가"] or 0)
        rk = 1 - float(lo) / p if p > 0 else 0
        b = (float(mdv) < 80, float(mrs) < 30, q == "s" and k == "0", .10 <= rk <= .25, lucky(r["운"]), float(tv) >= 10, str(r["티커"]) not in bad)
        out.append(s + "|" + "".join(str(int(x)) for x in b))
    df["BNF"] = out
    return df.drop(columns="_bnf")


def ok(v):
    return isinstance(v, str) and v.endswith("|" + "1" * len(KEYS))


def follow(p, key, o, h, c, fin):
    """매매 하나를 처음부터 다시 따라간다. fin = 종가가 확정된 봉 수. p: s 신호일, sp 신호 종가, rk 손절 폭"""
    for k in ("b", "bp", "av", "pa", "go", "u", "act", "x", "q", "qp", "w", "c", "r", "no"):
        p.pop(k, None)
    j = np.flatnonzero(key == p["s"])
    base = float(c[j[0]]) if len(j) else p["sp"]  # 무상증자·분할로 지난 값이 바뀌면 같이 바뀐다
    lo, tg = base * (1 - p["rk"]), base * (1 + 2 * p["rk"])
    p["lo"], p["tg"] = float(f"{lo:.6g}"), float(f"{tg:.6g}")
    i = np.flatnonzero((key > p["s"]) & (o > 0))
    if not len(i):
        return p
    i0 = int(i[0])
    b = float(o[i0])
    if not lo < b < tg:  # 시가가 이미 손절선 아래나 목표 위면 사지 않는다
        p.update(no=1, q=int(key[i0]), qp=b, r=0., w="시가가 손절선 아래" if b <= lo else "시가가 목표 위")
        return p
    u, sell = (1 - C) / b, False
    p.update(b=int(key[i0]), bp=b, av=b, pa=1., go=0., u=float(f"{u:.8g}"))
    for t in range(i0, len(c)):
        v = None
        if sell and o[t] > 0:
            v, w = float(o[t]), "손절"
        elif h[t] >= tg:
            v, w = max(tg, float(o[t])), "목표 도달"
        if v:
            p.update(q=int(key[t]), qp=float(f"{v:.6g}"), w=w, go=round(u * v * (1 - C), 5), u=0., c=float(f"{v:.6g}"), r=round((u * v * (1 - C) - 1) * 100, 1))
            return p
        if t >= fin:
            break
        sell = sell or c[t] < lo * (1 - 1e-5)
    p.update(c=float(c[-1]), r=round((u * c[-1] * (1 - C) - 1) * 100, 1))
    if sell:
        p["act"] = ["손절"]
    return p


def money(M, log, today, kospi, px):
    """START부터 뜬 신호만으로 돈 1을 굴린 평가액. px(코드) = 오늘 종가"""
    last = M["days"][-1][0] if M["days"] else START
    if today <= last:
        return M
    L = {f"{p['t']}_{p['s']}": p for p in log if not p.get("h") and p["s"] >= START and p.get("b")}
    E = sorted([(p["b"], 1, i, k) for i, (k, p) in enumerate(L.items()) if last < p["b"] <= today] + [(p["q"], 2, i, k) for i, (k, p) in enumerate(L.items()) if p.get("q") and last < p["q"] <= today])
    for _, w, _, k in E:
        p = L[k]
        if w == 1:
            m = min(M["cash"], M["eq"] * .2 * min(1, .10 / p["rk"]))
            if len(M["pos"]) < SLOTS and m >= M["eq"] * .02:
                M["cash"] -= m
                M["pos"][k] = {"m": m, "u": m * (1 - C) / p["bp"]}
                M["n"] += 1
        elif k in M["pos"]:
            x = M["pos"].pop(k)
            g = x["u"] * p["qp"] * (1 - C)
            M["cash"] += g
            M["end"] += 1
            M["win"] += int(g > x["m"])
    M["eq"] = M["cash"] + sum(x["u"] * (px(L[k]["t"]) if k in L else 0) for k, x in M["pos"].items())
    M["days"].append([today, round(kospi / M["base"], 5), round(M["eq"], 5)])
    return M


def update(df, path):
    from collector import closed_flags, fchart
    ymd = lambda ts: int(f"{ts:%y%m%d}")
    try:
        L = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        L = {"from": ymd(datetime.now(KST)), "log": [], "fw": {"base": None, "cash": 1., "eq": 1., "pos": {}, "n": 0, "win": 0, "end": 0, "days": []}}
    if L.get("v") != VER:
        old = json.loads((Path(__file__).parent / "mine7_seed.json").read_text(encoding="utf-8"))
        L.update(v=VER, log=old + [p for p in L["log"] if not p.get("h")])
    ix = fchart("KOSPI", "day", 5)
    day = pd.Timestamp(str(int(ix["date"].iloc[-1])))
    today = ymd(day)
    closed = today < ymd(datetime.now(KST)) or bool(closed_flags("kr", day)[0])
    if L["fw"]["base"] is None:
        k = ix[ix["date"].astype(int) % 1000000 <= START]["close"]
        L["fw"]["base"] = float(k.iloc[-1] if len(k) else ix["close"].iloc[0])
    for p in L["log"]:
        if p.get("q"):
            continue
        try:
            x = fchart(p["t"], "day", 400)
        except Exception:
            continue
        key = (x["date"].astype(int) % 1000000).to_numpy()
        follow(p, key, *(x[k].to_numpy(float) for k in ("open", "high", "close")), len(x) - (0 if closed or key[-1] != today else 1))
    on = df[df["BNF"].map(ok)] if "BNF" in df else df.iloc[:0]
    on = on.assign(_m=on["BNF"].map(lambda s: float(s.split(",")[1]))).sort_values("_m")
    L["on"] = [str(t) for t in on["티커"]]
    if closed:
        have = {p["t"] for p in L["log"] if not p.get("q")} | {p["t"] for p in L["log"] if p["s"] == today}
        room = SLOTS - sum(1 for p in L["log"] if not p.get("q") and p.get("k"))
        for r in on.to_dict("records"):
            t, f = str(r["티커"]), r["BNF"].split(",")
            if t not in have:
                L["log"].append({"t": t, "n": r["종목"], "s": today, "sp": float(f[5]), "rk": round(1 - float(f[3]) / float(f[5]), 7), "k": int(room > 0)})
                room -= 1
        C_ = dict(zip(df["티커"].astype(str), pd.to_numeric(df["종가"], errors="coerce")))
        L["fw"] = money(L["fw"], L["log"], today, float(ix["close"].iloc[-1]), lambda t: float(C_.get(t) or 0))
        L["day"] = today
    L["log"] = L["log"][-500:]
    Path(path).write_text(json.dumps(L, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return L


def brief(L):
    """카드가 읽는 것"""
    w = L["fw"]
    return {"from": L.get("from"), "on": L.get("on"), "log": L["log"][-250:], "fw": {k: w[k] for k in ("n", "win", "end", "days")}}
