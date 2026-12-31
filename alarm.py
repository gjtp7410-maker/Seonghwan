"""새 매수 신호와 나눠 팔 때를 알린다. 사용: python3 alarm.py <data 브랜치 폴더> [--hold <보유 기록 파일>] [--day YYMMDD]
보유 기록 파일: 카드 저장소의 mine 모음을 db_list as_file로 받은 것(한 줄에 문서 하나). 첫 낱말마다 한 줄씩 적는다
신호 = 새 매수 신호, 매도 = 내가 산 종목을 팔 때(오늘 새로 닿았거나 어제부터), 모델매도 = 모델이 산 것으로 기록한 종목, 계속 = 전부터 팔 기준 아래, 신호없음 / 휴장 / 실패"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

SOFT, HARD, HALF = .04, .10, .5  # mine.py의 RULE과 같다 (test: python3 alarm.py --check)


def book(x) -> dict:
    """산 기록과 판 기록에서 평균 산 값, 처음 산 수량, 남은 수량, 판 수익을 센다. 기록(tr)이 없으면 산 값·수량 하나로 본다
    tr: [{k: 'b' 삼 | 's' 팜, d: 날짜, p: 값, q: 수량, w: '1/4' | '반' | '더' | ''}]"""
    T = x.get("tr") or [{"k": "b", "d": x.get("d") or "", "p": float(x.get("p") or 0), "q": float(x.get("q") or 0), "w": ""}]
    b, s = [t for t in T if t["k"] == "b"], [t for t in T if t["k"] == "s"]
    q0 = sum(t["q"] for t in b)
    av = sum(t["p"] * t["q"] for t in b) / q0 if q0 else (b[0]["p"] if b else 0)
    return {"av": av, "q0": q0, "q": q0 - sum(t["q"] for t in s), "d": b[0]["d"] if b else "", "ct": sum(t.get("w") == "1/4" for t in s),
            "hc": any(t.get("w") == "반" for t in s), "pl": sum((t["p"] - av) * t["q"] for t in s)}


def todo(h, c, ma, st):
    """종가 c에서 할 일: (이름, 까닭, 몇 주) 또는 None. 국내 최종 모델의 파는 규칙"""
    av, q = h["av"], h["q"]
    if not (av > 0 and c > 0):
        return None
    if c <= av * (1 - HARD):
        return "모두 팔기", "산 값보다 10% 넘게 내림", q
    if ma and c < ma:
        return "모두 팔기", "120일선 아래로 마감", q
    if c <= av * (1 - SOFT):
        if st != 1:
            return "모두 팔기", "산 값보다 4% 넘게 내리고 일봉도 매도", q
        if not h["hc"]:
            return "절반 팔기", "산 값보다 4% 넘게 내림", min(q, max(1, h["q0"] * HALF // 1)) if q else 0
    if h["ct"] < 3 and c >= av * (h["ct"] + 2):
        return "4분의 1 팔기", f"산 값의 {h['ct'] + 2}배 도달", min(q, max(1, round(h["q0"] / 4))) if q else 0
    return None


def closes(s):
    """peaks의 _c: '마지막 날짜,최저,최고,두 글자씩 36진수'"""
    if not s:
        return []
    _, lo, hi, v = s.split(",")
    return [float(lo) + int(v[i:i + 2], 36) / 1295 * (float(hi) - float(lo)) for i in range(0, len(v), 2)]


def back(day, n):
    """평일 기준 n일 전"""
    while n:
        day -= timedelta(days=1)
        n -= day.weekday() < 5
    return day


def sells(D, docs, day):
    j = json.loads((D / "kr.json").read_text(encoding="utf-8"))
    R = {str(r[0]): dict(zip(j["columns"], r)) for r in j["data"]}
    P = json.loads((D / "peaks_kr.json").read_text(encoding="utf-8")).get("_c") or {}
    out = []
    for x in docs:
        t = str(x.get("t"))
        if x.get("m") != "kr" or x.get("k") == "done" or not float(x.get("p") or 0) > 0:
            continue
        r, h = R.get(t), book(x)
        if r is None:
            out.append(["실패", f"보유 종목 {t}의 시세를 찾지 못함"])
            continue
        c, g, m = float(r["종가"]), r.get("등락률") or 0, r.get("MA120이격")
        ma, st, ago = c / (1 + m / 100) if m is not None else 0, r.get("ST일"), r.get("ST일_경과")
        now = todo(h, c, ma, st)
        if not now:
            continue
        C = closes(P.get(t))
        old = [(back(day, 1), c / (1 + g / 100), -st if ago == 0 and st else st), (back(day, 2), C[-3] if len(C) > 2 else None, -st if ago in (0, 1) and st else st)]
        same = [p is not None and not (h["d"] and f"{d:%Y-%m-%d}" < h["d"]) and (todo(h, p, ma, s) or [None])[0] == now[0] for d, p, s in old]
        q = int(now[2]) if now[2] else 0
        won = f"{(c - h['av']) * q:+,.0f}원" if q else ""
        out.append(["계속" if all(same) else "매도", t, r["종목"], now[0], f"{q:,}주" if q else "수량을 안 적음", now[1], f"종가 {c:,.0f}원", f"산 값 {h['av']:,.0f}원 ({(c / h['av'] - 1) * 100:+.1f}%)", f"이만큼 팔면 {won}" if won else ""])
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dir")
    a.add_argument("--hold")
    a.add_argument("--day")
    a = a.parse_args()
    D, now = Path(a.dir), datetime.now(timezone(timedelta(hours=9)))
    day = datetime.strptime(a.day, "%y%m%d") if a.day else now
    today = int(f"{day:%y%m%d}")
    L, meta = (json.loads((D / f"{n}.json").read_text(encoding="utf-8")) for n in ("mine4", "meta"))
    if L.get("day") != today:
        ok = meta["kr"]["updated"] >= f"{day:%Y-%m-%d} 15:41" and not (meta.get("mine4") or {}).get("err")
        print("휴장" if ok else f"실패 | 국내 데이터 {meta['kr']['updated']} {(meta.get('mine4') or {}).get('err') or ''}")  # 마감 뒤에 받았는데 오늘 봉이 없으면 휴장
        return
    out = [["신호", p["t"], p["n"], f"종가 {round(p['sp']):,}원", "살 자리 있음" if p.get("k") else "5종목이 다 차서 모델은 안 삼"] for p in L["log"] if p["s"] == today and not p.get("h")]
    for p in L["log"]:
        for w in p.get("act") or [] if p.get("k") and p.get("b") and not p.get("q") else []:
            if w != "더 사기":
                out.append(["모델매도", p["t"], p["n"], {"1/4 매도": "처음 산 수량의 4분의 1 팔기", "반 손절": "처음 산 수량의 절반 팔기"}.get(w, f"남은 것 모두 팔기 ({w})"), f"종가 {p['c']:,.0f}원", f"산 값 {p['av']:,.0f}원"])
    if a.hold:
        try:
            docs = [json.loads(x)["data"] for x in Path(a.hold).read_text(encoding="utf-8").splitlines() if x.strip().startswith("{") and '"data"' in x]
            out += sells(D, docs, day)
        except Exception as e:
            out.append(["실패", f"보유 종목 확인 {e!r}"[:200]])
    if not any(x[0] in ("신호", "매도", "모델매도", "실패") for x in out):
        print("신호없음")
    for x in out:
        print(" | ".join(y for y in x if y))


if __name__ == "__main__":
    main()
