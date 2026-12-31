"""2027년 실제 성적판: 2026-12-31에 고정한 국내 세 모델(최종·보조1·보조2)이 그 뒤에 낸 신호만으로 돈 1을 굴린다.
시험 프로그램과 같은 규칙: 신호 다음 거래일 시가, 전날 평가액의 20%(남은 현금까지만), 최대 5종목, 비용은 사고팔 때 0.15%씩(왕복 0.30%).
매매가 언제 일어났는지는 mine4·5·6.json의 기록(mine.follow)을 쓰고, 여기서는 현금과 수량을 따라가며 날마다 평가액만 적는다.
data/forward.json: days = [날짜, 코스피, 최종, 보조1, 보조2] (시작 = 1), m = 모델마다 {cash, pos, n 매수, win 이익, end 끝난 매매}"""
import json
from pathlib import Path

START, C = 261231, .0015  # 이 날 뒤의 신호부터
NAMES = ("mine4", "mine5", "mine6")


def new():
    return {"from": START, "base": None, "days": [], "m": {k: {"cash": 1., "pos": {}, "n": 0, "win": 0, "end": 0} for k in NAMES}}


def events(p, lo, hi):
    """매매 하나에서 lo < 날짜 <= hi인 일: (날짜, 순서, 종류, 값). 순서 0 팔기, 1 더 사기, 2 새로 사기"""
    E = [(p["b"], 2, "buy", p["bp"])]
    E += [(d, 0, "cut", v) for d, v in p.get("ct") or []]
    if p.get("hc"):
        E.append((*p["hc"][:1], 0, "half", p["hc"][1]))
    if p.get("ad"):
        E.append((p["ad"][0], 1, "add", p["ad"][1]))
    if p.get("q") and p.get("w") != "나눠 팔기 끝":
        E.append((p["q"], 0, "all", p["qp"]))
    return [e for e in E if lo < e[0] <= hi]


def step(M, log, lo, today):
    """모델 하나를 lo 다음 날부터 today까지 굴리고 오늘 종가 평가액을 돌려준다"""
    L = {f"{p['t']}_{p['s']}": p for p in log if not p.get("h") and p["s"] > START and p.get("b")}
    E = sorted((e[0], e[1], i, k, e) for i, (k, p) in enumerate(L.items()) for e in events(p, lo, today))  # 같은 날 여러 개면 기록 순서(RS가 높은 순서)
    val = M.get("eq", 1.)
    for _, _, _, k, (_, _, w, px) in E:
        x = M["pos"].get(k)
        if w == "buy":
            m = min(M["cash"], val / 5)
            if len(M["pos"]) >= 5 or m < val * .02:
                continue
            M["pos"][k] = {"u": m * (1 - C) / px, "u0": m * (1 - C) / px, "paid": m, "got": 0., "w": m}
            M["cash"] -= m
            M["n"] += 1
        elif x is None:
            continue
        elif w == "add":
            m = min(M["cash"], x["w"] * .5)
            if m > 1e-6:
                M["cash"] -= m
                x["paid"] += m
                x["u"] += m * (1 - C) / px
                x["u0"] += m * (1 - C) / px
        else:
            v = min(x["u"], x["u0"] * {"cut": .25, "half": .5, "all": 9.}[w])
            M["cash"] += v * px * (1 - C)
            x["got"] += v * px * (1 - C)
            x["u"] -= v
            if x["u"] <= x["u0"] * 1e-9:
                M["end"] += 1
                M["win"] += x["got"] > x["paid"]
                del M["pos"][k]
    M["eq"] = M["cash"] + sum(x["u"] * L[k]["c"] for k, x in M["pos"].items() if k in L)
    return M["eq"]


def update(logs, path: Path, today: int, kospi: float) -> dict:
    """장이 끝난 날에만 부른다. logs = {"mine4": 기록, ...}"""
    F = json.loads(path.read_text(encoding="utf-8")) if path.exists() else new()
    last = F["days"][-1][0] if F["days"] else START
    if F["base"] is None or today <= START:  # 시작 전날의 코스피 종가를 기준으로 둔다
        F["base"] = kospi
    elif today > last:
        F["days"].append([today, round(kospi / F["base"], 5)] + [round(step(F["m"][k], logs[k], last, today), 5) for k in NAMES])
    path.write_text(json.dumps(F, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return F


def brief(F) -> dict:
    """카드에 줄 요약"""
    return {"from": F["from"], "days": F["days"][-500:], "m": {k: {"n": v["n"], "win": v["win"], "end": v["end"], "hold": len(v["pos"])} for k, v in F["m"].items()}}
