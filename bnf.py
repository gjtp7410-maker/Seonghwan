"""BNF 이격도 매매법(영상 기준) 시험. 규칙은 결과를 보기 전에 정했다.
지켜보기: 같은 하락(MACD 막대가 0 아래인 구간) 안에서 종가/25일선 < 0.80 이고 RSI14 < 30 인 날이 있었다
매수: MACD 막대가 0 위로 올라온 날의 종가 / 손절: 종가가 그 구간 최저가 아래 → 그날 종가 / 목표: 손절 폭의 2배(장중 닿으면)"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from collector import fchart
FEE = .0015
j = json.load(open("data/kr.json")); K = pd.DataFrame(j["data"], columns=j["columns"])
K = K[K["시장"].isin(["KOSPI", "KOSDAQ"]) & ~K["종목"].str.contains("스팩")]
ST = K.set_index("티커")[["종목", "시장", "운"]].to_dict("index")
def bars(k):
    for _ in range(3):
        try:
            d = fchart(k, "day", 5000); d = d[(d["high"] > 0) & (d["volume"] > 0)].drop_duplicates("date")
            return pd.DataFrame({c: d[c].to_numpy(float) for c in ("open", "high", "low", "close", "volume")}, index=d["date"].astype(int).to_numpy())
        except Exception: pass
    return None
def rsi(c, n=14):
    x = c.diff(); return 100 - 100 / (1 + x.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean() / (-x.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean())
def prep(d):
    c = d["close"]; d["dv"] = c / c.rolling(25).mean(); d["rs"] = rsi(c); e = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["hs"] = e - e.ewm(span=9, adjust=False).mean(); d["tv"] = (c * d["volume"]).rolling(20).mean(); return d
def walk(o, h, l, c, i, px, sl, tg):
    for t in range(i, len(c)):
        if h[t] >= tg: return t, max(tg, o[t]), 1
        if c[t] < sl: return t, c[t], 0
    return len(c) - 1, c[-1], 2
IX = {}
for m in ("KOSPI", "KOSDAQ"):
    x = bars(m); IX[m] = (x["close"] > x["close"].rolling(120).mean()).astype(int); IX[m + "c"] = x["close"]
def one(k):
    d = bars(k)
    if d is None or len(d) < 300: return [], None
    d = prep(d); o, h, l, c, dv, rs, hs, tv = (d[x].to_numpy() for x in ("open", "high", "low", "close", "dv", "rs", "hs", "tv")); D = d.index.to_numpy(); R = []; s = None; up = IX[ST[k]["시장"]].reindex(D).ffill().fillna(0).to_numpy()
    for i in range(60, len(c)):
        if hs[i] <= 0:
            if hs[i - 1] > 0 or s is None: s = i
            continue
        if hs[i - 1] > 0 or s is None: continue
        mdv, mrs, lo = np.nanmin(dv[s:i + 1]), np.nanmin(rs[s:i + 1]), l[s:i + 1].min(); a = s; s = None
        if not (mdv < .80 and mrs < 30) or not lo < c[i]: continue
        # 예전에 멈췄던 가격: 이번 하락 20일 전보다 앞 1년 안의 저점(앞뒤 10일 최저)과 3% 안
        q0 = max(10, a - 270); pv = [l[t] for t in range(q0, a - 20) if l[t] == l[t - 10:t + 11].min()]; sp = any(abs(lo / x - 1) < .03 for x in pv)
        r = {"k": k, "d": int(D[i]), "px": c[i], "rk": 1 - lo / c[i], "mdv": mdv, "dv": dv[i], "up": int(up[i]), "sp": int(sp), "tv": tv[i]}
        x, p, w = walk(o, h, l, c, i + 1, c[i], lo, c[i] + 2 * (c[i] - lo)) if i + 1 < len(c) else (i, c[i], 2)
        r.update(x=int(D[x]), n=x - i, w=w, r=p * (1 - FEE) / (c[i] * (1 + FEE)) - 1)
        if i + 1 < len(c):  # 다음 날 시가에 사면
            e = o[i + 1]; x2, p2, w2 = walk(o, h, l, c, i + 1, e, lo, e + 2 * (e - lo)) if e > lo else (i + 1, e, 2); r["r2"] = p2 * (1 - FEE) / (e * (1 + FEE)) - 1
            f = lambda n: c[min(i + n, len(c) - 1)] / c[i] - 1; r["f20"] = f(20)
        j0 = a + int(np.nanargmax((dv[a:i + 1] < .8))) ; x3, p3, w3 = (j0 + 20, c[min(j0 + 20, len(c) - 1)], 0); r["now"] = p3 / c[j0] - 1  # 80 아래로 내려온 날 바로 사서 20일
        R.append(r)
    return R, (o, h, l, c, D, tv)
with ThreadPoolExecutor(10) as p: Z = dict(zip(ST, p.map(one, ST)))
T = pd.DataFrame([r for z in Z.values() for r in z[0]]); T = T[T["d"] >= 20070101]; print("종목", sum(z[1] is not None for z in Z.values()), "신호", len(T), "기간", T.d.min(), T.d.max())
def st(n, x, c="r"):
    v = x[c].dropna(); w = v > 0
    if len(v) < 5: print(f"{n:28s} {len(v)}건"); return
    print(f"{n:28s} {len(v):5d}건 이긴비율 {w.mean():5.1%} 평균 {v.mean():+6.2%} 가운데 {v.median():+6.2%} 이길때 {v[w].mean():+6.1%} 질때 {v[~w].mean():+6.1%} 손익비합 {v[w].sum() / -v[~w].sum():.2f} 보유 {x['n'].median():.0f}일 손절폭 {x['rk'].median():.1%}")
L = T[T.tv >= 1e9]
st("전체", T); st("거래대금 10억 이상", L); st(" 다음 날 시가 매수", L, "r2"); st(" 80 아래 첫날 바로 20일", L, "now"); st(" 신호 뒤 20일", L, "f20")
st(" 지수 120일선 위", L[L.up == 1]); st(" 지수 120일선 아래", L[L.up == 0])
B = L[((L.up == 1) | (L.mdv < .70))]; st(" 시장별 기준(약하면 70)", B); st(" 약한 시장+70 아래", L[(L.up == 0) & (L.mdv < .70)])
st(" 예전 저점 겹침", L[L.sp == 1]); st(" 예전 저점 안 겹침", L[L.sp == 0]); st(" 이격도 85 이상에서", L[L.dv >= .85]); st(" 손절폭 10% 이하", L[L.rk <= .10]); st(" 손절폭 10~20%", L[(L.rk > .10) & (L.rk <= .2)]); st(" 손절폭 20% 초과", L[L.rk > .2])
for a, b in ((2007, 2011), (2012, 2016), (2017, 2021), (2022, 2026)): st(f" {a}~{b}", L[(L.d // 10000).between(a, b)])
for y, g in L.groupby(L.d // 10000): print("  ", y, len(g), f"{(g.r > 0).mean():.0%} {g.r.mean():+.1%}")
N = L[L.d >= 20240101]; lk = N.k.map(lambda k: str(ST[k]["운"] or "")); st(" 2024~ 모두", N); st(" 2024~ 9운·1운 업종", N[lk.str.contains(r"9:|1:")])
# 같은 손절폭·목표로 같은 날 아무 종목이나 샀다면
rng = np.random.default_rng(1); ks = [k for k, z in Z.items() if z[1] is not None]; V = []
pos = {k: {int(d): i for i, d in enumerate(Z[k][1][4])} for k in ks}
for r in L.itertuples():
    c_ = 0
    for _ in range(200):
        if c_ >= 5: break
        k = ks[rng.integers(len(ks))]; i = pos[k].get(r.d); o, h, l, c, D, tv = Z[k][1]
        if i is None or i < 30 or i + 1 >= len(c) or not tv[i] >= 1e9: continue
        x, p, w = walk(o, h, l, c, i + 1, c[i], c[i] * (1 - r.rk), c[i] * (1 + 2 * r.rk)); V.append({"r": p * (1 - FEE) / (c[i] * (1 + FEE)) - 1, "n": x - i, "rk": r.rk}); c_ += 1
st("같은 날 아무 종목", pd.DataFrame(V))
# 5칸에 20%씩(손절폭이 10%보다 넓으면 그만큼 적게). 같은 날 신호가 많으면 더 많이 벌어진 순
def port(X, t0, nm, sz=True):
    X = X[X.d >= t0]; cal = np.array(sorted(x for x in IX["KOSPIc"].index if x >= t0)); G = {d: g.sort_values("mdv") for d, g in X.groupby("d")}; cash, H, E, W = 1., [], [], []
    for d in cal:
        for q in [q for q in H if q["x"] <= d]: cash += q["a"] * (1 + q["r"]); W.append(q["r"]); H.remove(q)
        val = lambda q: q["a"] * (Z[q["k"]][1][3][min(np.searchsorted(Z[q["k"]][1][4], d, "right") - 1, len(Z[q["k"]][1][3]) - 1)] / q["px"])
        eq = cash + sum(map(val, H))
        if d in G:
            for r in G[d].itertuples():
                if len(H) >= 5: break
                if r.x <= d or any(q["k"] == r.k for q in H): continue
                a = min(eq * .2 * (min(1, .10 / r.rk) if sz else 1), cash)
                if a <= 0: break
                cash -= a; H.append({"k": r.k, "a": a, "px": r.px, "x": r.x, "r": r.r})
        E.append(cash + sum(map(val, H)))
    E = np.array(E); y = len(cal) / 246; W = np.array(W); dd = (E / np.maximum.accumulate(E) - 1).min()
    print(f"계좌 {nm:22s} {cal[0]}~{cal[-1]} 1년 {E[-1] ** (1 / y) - 1:+.1%} 최대하락 {dd:.1%} 매매 {len(W)}번 이긴비율 {(W > 0).mean():.1%} 최근6개월 {E[-1] / E[-124] - 1:+.1%}")
for t in (20070101, 20170417, 20220101):
    port(L, t, "영상 기준"); port(L, t, "영상 기준(금액 고정)", False); port(B, t, "시장별 기준"); port(L[L.up == 1], t, "지수 120일선 위만"); port(L[L.sp == 1], t, "예전 저점 겹침")
for m in ("KOSPI", "KOSDAQ"):
    x = IX[m + "c"]
    for t in (20070101, 20170417, 20220101): z = x[x.index >= t]; print(m, t, f"1년 {(z.iloc[-1] / z.iloc[0]) ** (246 / len(z)) - 1:+.1%} 최대하락 {(z / z.cummax() - 1).min():.1%}")
for nm in ("넥슨게임즈", "타이거일렉", "위메이드맥스", "두산테스나", "에코프로에이치엔", "HD현대마린솔루션", "에코프로머티"):
    k = [a for a, b in ST.items() if b["종목"] == nm]
    if k: print("사례", nm, [(r.d, f"{r.r:+.0%}", r.n, f"손절폭 {r.rk:.0%}") for r in T[T.k == k[0]].itertuples()][-8:])
W = L[L.w == 2]; print("아직 안 끝남", len(W), [(ST[r.k]["종목"], r.d, f"{r.r:+.1%}") for r in W.itertuples()][-20:])
