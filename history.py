"""국내 업종 분류(9운·1운, 업종)와 상장 목록을 날짜로 남긴다. 나중에 '그날 알 수 있던 분류'로만 시험하기 위한 기록이다.
history/base.json: 2026-12-31에 고정한 처음 분류(고치지 않는다). data/hist.json: 그 뒤 바뀐 것만 [날짜, 종목코드, 종류, 새 값]"""
import hashlib, json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import mine

BASE = Path(__file__).parent / "history" / "base.json"
KIND = ("이름", "업종", "운")


def snap(df) -> dict:
    """종목코드 → [이름, 업종, 운]. ETF는 뺀다"""
    d = df[df["시장"] != "ETF"]
    s = lambda v: v if isinstance(v, str) and v else ""
    return {str(t): [s(a), s(b), s(c)] for t, a, b, c in zip(d["티커"], d["종목"], d["업종"], d["운"])}


def rule() -> str:
    """분류 규칙이 바뀌었는지 알아보는 짧은 표시"""
    return hashlib.sha1(json.dumps([mine.T9, mine.U9, mine.T1, mine.U1], ensure_ascii=False).encode()).hexdigest()[:8]


def at(day: str, H: dict) -> dict:
    """그날의 분류. 상장이 끝난 종목은 빠진다"""
    B = json.loads(BASE.read_text(encoding="utf-8"))
    x = {k: list(v) for k, v in B["x"].items()}
    gone = set()
    for d, t, k, v in H["chg"]:
        if d > day:
            break
        if k == "목록에서 빠짐":
            gone.add(t)
        elif k == "목록에 들어옴":
            gone.discard(t)
            x[t] = list(v)
        else:
            x[t][KIND.index(k)] = v
    return {k: v for k, v in x.items() if k not in gone}


def update(df, path: Path) -> dict:
    now = snap(df)
    today = f"{datetime.now(timezone(timedelta(hours=9))):%Y-%m-%d}"
    H = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"from": json.loads(BASE.read_text(encoding="utf-8"))["day"], "rule": [], "chg": []}
    old = at("9999", H)
    new = [[today, t, "목록에 들어옴", v] for t, v in now.items() if t not in old]
    new += [[today, t, "목록에서 빠짐", ""] for t in old if t not in now]
    new += [[today, t, KIND[i], v[i]] for t, v in now.items() if t in old for i in range(3) if v[i] != old[t][i]]
    if len({c[1] for c in new}) > .15 * len(old):  # 자료를 덜 받은 날. 잘못된 변화를 적지 않는다
        raise ValueError(f"바뀐 종목이 {len(new)}개로 너무 많아 적지 않음")
    if not H["rule"] or H["rule"][-1][1] != rule():
        H["rule"].append([today, rule()])
    H["chg"] += new
    path.write_text(json.dumps(H, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {"from": H["from"], "all": len(H["chg"]), "new": len(new)}
