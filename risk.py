"""투자에서 빼는 게 나은 종목 표시: 거래소 공시(KIND)·네이버 재무·나스닥 상태·바이낸스·업비트에서 하루 한 번 모아 data/risk.json에 저장.
x = 회색으로 표시하는 사유, w = 회색은 아니지만 주의할 점, g = 황금색으로 표시하는 우량 조건(국내만)"""
import html
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import requests

from collector import BINANCE, DATA, KST, UA, get, log

KIND = "https://kind.krx.co.kr/investwarn/"
KH = {**UA, "Referer": "https://kind.krx.co.kr/", "X-Requested-With": "XMLHttpRequest"}
VER = 4  # 기준을 바꾸면 올려서 그날 다시 확인하게 한다
CAN = {}  # 캔슬림용 이익 증가율: {종목: [최근 분기 영업이익 1년 전 같은 분기 대비 %, 최근 3개년 EPS 연평균 증가율 %]}. None = 셀 수 없음, 999 = 흑자 전환, -999 = 적자
norm = lambda s: re.sub(r"\s|\(주\)|㈜", "", html.unescape(str(s))).upper()


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def kind(page, sub, fwd, **kw):
    """KIND 목록 한 번에 받기 → [[칸…], …]"""
    for i in range(3):
        try:
            r = requests.post(KIND + page, headers=KH, timeout=30, data={
                "method": sub, "currentPageSize": "3000", "pageIndex": "1", "orderMode": "1", "orderStat": "D",
                "searchMode": "", "searchCodeType": "", "searchCorpName": "", "repIsuSrtCd": "", "marketType": "", "forward": fwd, **kw})
            r.raise_for_status()
            break
        except Exception:
            if i == 2:
                raise
            time.sleep(3)
    out = []
    for tr in re.findall(r"<tr.*?</tr>", r.text, flags=re.S):
        td = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", x)).strip() for x in re.findall(r"<td.*?</td>", tr, flags=re.S)]
        if len(td) >= 3:
            out.append(td)
    return out


SHORT = [("반기검토의견|감사의견|감사범위|의견거절|부적정", "감사의견 문제"), ("자본전액잠식|전액 ?잠식", "전액 자본잠식"), ("자본잠식", "자본잠식 50% 이상"),
         ("법인세비용차감전", "큰 적자 반복"), ("영업손실", "5년 연속 영업적자"), ("매출액", "매출 미달"), ("시가총액", "시가총액 미달"), ("동전주|주가 미달", "주가 1,000원 미만"),
         ("회생절차|파산", "회생·파산 절차"), ("실질심사", "상장폐지 심사 중"), ("상장폐지", "상장폐지 사유 발생"), ("보고서 미제출", "보고서 미제출"), ("SPAC", "스팩 합병 기한 임박"),
         ("내부회계", "내부회계관리 문제"), ("불성실", "불성실공시"), ("횡령|배임", "횡령·배임"), ("거래량|주식분산|분산", "거래·주식분산 미달"), ("자기자본", "자기자본 미달")]


def short(t):
    return list(dict.fromkeys(b for a, b in SHORT if re.search(a, t))) or [t[:24]]


def quarter(c):
    """최근 확정 분기 영업이익(없으면 순이익)이 1년 전 같은 분기보다 몇 % 늘었나"""
    try:
        f = get(f"https://m.stock.naver.com/api/stock/{c}/finance/quarter", retries=2, timeout=12).json()["financeInfo"]
        k = max(t["key"] for t in f["trTitleList"] if t["isConsensus"] == "N"); p = str(int(k) - 100)
        for n in ("영업이익", "당기순이익"):
            z = next((r["columns"] for r in f["rowList"] if r["title"] == n), {})
            a, b = (num((z.get(x) or {}).get("value")) for x in (p, k))
            if a is not None and b is not None:
                return -999 if b <= 0 else 999 if a <= 0 else round(max(min((b / a - 1) * 100, 998), -99))
    except Exception:
        pass
    return None


def growth3(e):
    if len(e) < 3 or None in e:
        return None
    return -999 if e[-1] <= 0 else 999 if e[0] <= 0 else round(max(min(((e[-1] / e[0]) ** .5 - 1) * 100, 998), -99))


def kr():
    J = json.loads((DATA / "kr.json").read_text(encoding="utf-8"))
    D = [dict(zip(J["columns"], r)) for r in J["data"]]
    D = [d for d in D if d["시장"] != "ETF"]
    byname = {norm(d["종목"]): d["티커"] for d in D}
    X, W, G, src = {}, {}, {}, {}
    add = lambda t, c, s: (lambda L: s in L or L.append(s))(t.setdefault(c, []))
    K = {}  # 거래소(KIND)에서 온 표시는 출처별로 따로 모은다. 받지 못한 출처는 지난번 것을 이어 쓴다
    kadd = lambda n, t, c, s: K.setdefault(n, []).append(["x" if t is X else "w", c, s])
    today = datetime.now(KST)
    year = {"fromDate": f"{today - timedelta(days=365):%Y-%m-%d}", "toDate": f"{today:%Y-%m-%d}"}

    def rows(name, *a, **k):
        try:
            z = kind(*a, **k)
            src[name] = len(z)
            return z
        except Exception as e:
            log("  KIND 실패", name, repr(e)[:150])
            src[name] = None
            return []

    miss = []
    for nm, day, why, *_ in rows("관리종목", "adminissue.do", "searchAdminIssueSub", "adminissue_sub"):
        c = byname.get(norm(nm))
        if c:
            kadd("관리종목", X, c, "관리종목: " + ", ".join(short(why)))
        else:
            miss.append(nm)
    log("  관리종목 중 목록에 없는 이름", len(miss), miss[:40])
    for td in rows("환기종목", "hwangiissue.do", "searchHwangiIssueSub", "hwangiissue_sub"):
        c = next((byname[norm(t)] for t in td if norm(t) in byname), None)
        if c:
            kadd("환기종목", X, c, "투자주의환기종목: " + ", ".join(short(td[-1])))
    for td in rows("횡령배임", "investattentEmbezzlement.do", "searchInvestAttentEmbezzlementSub", "investattentEmbezzlement_sub", tabType="2", searchType="", **year):
        c = next((byname[norm(t)] for t in td if norm(t) in byname), None)
        if c:
            kadd("횡령배임", W, c, "최근 1년 안 횡령·배임 공시")  # 큰 회사 직원의 작은 사건도 섞여 있어 주의만
    pts = Counter()
    for td in rows("불성실공시", "undisclosure.do", "searchUnfaithfulDisclosureCorpSub", "undisclosure_sub", **year):
        c = byname.get(norm(td[1]))
        if c:
            pts[c] += num(td[2]) or 0
    for c, p in pts.items():
        if p >= 10:
            kadd("불성실공시", X, c, f"공시위반 벌점 {p:g}점 (1년)")
        elif p >= 5:
            kadd("불성실공시", W, c, f"공시위반 벌점 {p:g}점 (1년)")

    kp = DATA / "kind.json"
    try:
        last = json.loads(kp.read_text(encoding="utf-8"))
    except Exception:
        last = {}
    for n in ("관리종목", "환기종목", "횡령배임", "불성실공시"):
        if src.get(n):
            last[n] = {"at": f"{today:%Y-%m-%d}", "L": K.get(n, [])}
        elif last.get(n):
            log(f"  {n}: {last[n]['at']} 자료 {len(last[n]['L'])}건을 이어 씀")
        for t, c, why in (last.get(n) or {}).get("L", []):
            add(X if t == "x" else W, c, why)
    kp.write_text(json.dumps(last, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    halted, cnt = set(), Counter()
    for m in ("KOSPI", "KOSDAQ"):
        pg = 1
        while True:
            z = get(f"https://m.stock.naver.com/api/stocks/marketValue/{m}", params={"page": pg, "pageSize": 100}).json().get("stocks") or []
            halted |= {s["itemCode"] for s in z if (s.get("tradeStopType") or {}).get("name") == "HALTED"}
            if len(z) < 100:
                break
            pg += 1
    src["거래정지"] = len(halted)

    def fin(d):
        c = d["티커"]
        if c[-1] != "0" or re.search("스팩|리츠", d["종목"]):  # 우선주·스팩·리츠는 재무 기준을 적용하지 않음
            return c, None
        try:
            f = get(f"https://m.stock.naver.com/api/stock/{c}/finance/annual", retries=2, timeout=12).json()["financeInfo"]
            ks = sorted(t["key"] for t in f["trTitleList"] if t["isConsensus"] == "N")
            es = sorted(t["key"] for t in f["trTitleList"] if t["isConsensus"] == "Y")[:1]  # 올해 증권사 예상
            est = {r["title"]: num((r["columns"].get(es[0]) or {}).get("value")) for r in f["rowList"]} if es else {}
            CAN[c] = [quarter(c), growth3([num((next((r for r in f["rowList"] if r["title"] == "EPS"), {"columns": {}})["columns"].get(k) or {}).get("value")) for k in ks[-3:]])]
            return c, (ks, est, {r["title"]: [num((r["columns"].get(k) or {}).get("value")) for k in ks] for r in f["rowList"]})
        except Exception:
            return c, None

    with ThreadPoolExecutor(max_workers=8) as ex:
        F = dict(ex.map(fin, D))
    src["재무"] = sum(v is not None for v in F.values())
    for d in D:
        c, p, cap = d["티커"], d["종가"], d["시총_억"]
        if c in halted:
            add(X, c, "거래정지 중")
        if not F.get(c):
            continue
        ks, est, f = F[c]
        last = lambda k: (f.get(k) or [None])[-1]
        ni, op, sales, mg = (f.get(k) or [] for k in ("당기순이익", "영업이익", "매출액", "영업이익률"))
        # 자본잠식 50%는 거래소 공시(위 관리·환기종목)로 확인. 여기서는 마지막 사업연도 자기자본이 마이너스인 경우만.
        # 지금 PBR이 플러스면 상장하면서 해소된 것(상장 전 상환전환우선주가 부채로 잡힌 회사)이라 제외
        gone = (last("BPS") or 1) <= 0 and not (d.get("PBR") or 0) > 0
        have = " ".join(X.get(c, []))
        if gone and "자본잠식" not in have:
            add(X, c, "전액 자본잠식")
        big = [n is not None and n <= -10 and e is not None and b is not None and (gone if b <= 0 else -e / b > .5)
               for n, e, b in zip(ni, f.get("EPS") or [], f.get("BPS") or [])]
        if sum(big) >= 2 and big[-1] and "큰 적자" not in have:  # 상장 전 숫자만 나빴던 회사가 걸리지 않게 마지막 해도 나쁠 때만
            add(X, c, "자기자본 절반 넘는 순손실 3년 중 2번 이상")
        if sales and sales[-1] is not None and sales[-1] < (50 if ks[-1] >= "2026" else 30) and "매출" not in have:
            add(X, c, f"연 매출 {sales[-1]:g}억 원")
        if len(op) >= 3 and all(v is not None and v < 0 for v in op[-3:]) and "영업적자" not in have:
            add(X, c, "3년 연속 영업적자")
        elif len(mg) >= 3 and all(v is not None for v in mg[-3:]) and mg[-3] > mg[-2] > mg[-1]:
            add(W, c, f"영업이익률 계속 하락 ({mg[-3]:.1f}→{mg[-2]:.1f}→{mg[-1]:.1f}%)")
        lim, prof = (300, 30) if d["시장"] == "KOSPI" else (200, 10)
        exempt = today.year >= 2027 and ni and (ni[-1] or 0) >= prof  # 2027년부터 이익 요건을 채우면 시가총액 기준에서 제외
        if cap is not None and cap < lim and not exempt and "시가총액" not in have:
            add(X, c, f"시가총액 {lim}억 원 미만")
        if p is not None and p < 1000 and "1,000원" not in have:
            add(X, c, "주가 1,000원 미만")
        # 우량: ①매출·영업이익 3개년 계속 증가 ②영업이익률이 3개년 전보다 낮지 않음 ③ROE 3년 모두 10% 이상 ④부채비율 100% 이하(금융회사 제외)
        roe, debt = (f.get("ROE") or [])[-3:], last("부채비율")
        up = lambda v: len(v) >= 3 and all(x is not None for x in v[-3:]) and 0 < v[-3] < v[-2] < v[-1]
        bank = bool(re.search("은행|보험|금융 지원|신탁", str(d.get("업종"))) or re.search("금융지주|금융$|증권|은행|보험|생명$|화재|캐피탈|카드$", d["종목"]))
        ok3 = len(ks) >= 3 and int(ks[-1][:4]) - int(ks[-3][:4]) == 2 and ks[-1] >= f"{today.year - 2}12"
        q = [ok3 and up(sales) and up(op), ok3 and len(mg) >= 3 and None not in mg[-3:] and mg[-1] >= mg[-3],
             ok3 and len(roe) == 3 and None not in roe and min(roe) >= 10, bank or (debt is not None and 0 <= debt <= 100)]
        cnt.update([i for i, v in enumerate(q, 1) if v])
        if all(q) and c not in X:
            y = f"{ks[-3][2:4]}~{ks[-1][2:4]}년"
            G[c] = [f"매출 {sales[-3]:,.0f}→{sales[-2]:,.0f}→{sales[-1]:,.0f}억 원 ({y})", f"영업이익 {op[-3]:,.0f}→{op[-2]:,.0f}→{op[-1]:,.0f}억 원",
                    f"영업이익률 {mg[-3]:.1f}→{mg[-2]:.1f}→{mg[-1]:.1f}%", f"ROE {roe[0]:.1f}→{roe[1]:.1f}→{roe[2]:.1f}%",
                    "부채비율 기준 제외 (금융회사)" if bank else f"부채비율 {debt:.0f}%"]
            e = est.get("영업이익")
            if e is not None and e < op[-1]:
                add(W, c, f"올해 영업이익은 {op[-1]:,.0f}→{e:,.0f}억 원으로 줄어들 전망 (증권사 예상)")
    log("  우량", len(G), "조건별", dict(cnt), [n["종목"] for n in D if n["티커"] in G][:60])
    return X, W, G, src


def us():
    J = json.loads((DATA / "us.json").read_text(encoding="utf-8"))
    D = [dict(zip(J["columns"], r)) for r in J["data"]]
    X, W, src = {}, {}, {}
    st = {}
    try:
        L = [x.split("|") for x in get("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt").text.splitlines()]
        i, s = L[0].index("Financial Status"), L[0].index("NASDAQ Symbol")
        st = {re.sub(r"[.\-]", "", x[s]): x[i] for x in L[1:] if len(x) == len(L[0])}
        src["나스닥 상태"] = sum(v not in ("N", "") for v in st.values())
    except Exception as e:
        log("  나스닥 상태 실패", repr(e)[:150])
        src["나스닥 상태"] = None
    for d in D:
        c = d["티커"]
        v = st.get(re.sub(r"[.\-]", "", c), "")
        w = [t for k, t in (("DGHK", "상장 유지 요건 미달"), ("EGJK", "정기보고서 제출 지연"), ("QHJK", "파산 절차")) if v and v in k]
        if d["종가"] is not None and d["종가"] < 1:
            w.append("주가 1달러 미만")
        if w:
            X[c] = w
        if d.get("PBR") is not None and d["PBR"] < 0:
            W[c] = ["자기자본이 마이너스 (자사주 매입 때문일 수도 있음)"]
    return X, W, {}, src


def crypto():
    J = json.loads((DATA / "crypto.json").read_text(encoding="utf-8"))
    X, src = {}, {}
    ids = {r[J["columns"].index("티커")]: str(r[J["columns"].index("코인")]) for r in J["data"]}
    base = lambda t: re.sub(r"[-/]?USDT$", "", t)
    try:
        z = get("https://www.binance.com/bapi/asset/v2/public/asset-service/product/get-products", params={"includeEtf": "true"}).json()["data"]
        mon = {x["b"] for x in z if "Monitoring" in (x.get("tags") or [])}
        src["바이낸스 모니터링"] = len(mon)
        T = {}
        for x in z:
            T.setdefault(x["b"], set()).update(t for t in x.get("tags") or [] if t)
        if len(T) > 200:  # 코인 종류(AI·밈·디파이…). model.py가 9운에 맞는 코인을 가를 때 쓴다
            (DATA / "coin_tag.json").write_text(json.dumps({b: sorted(t) for b, t in T.items() if t}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    except Exception as e:
        log("  바이낸스 태그 실패", repr(e)[:150]); mon = set(); src["바이낸스 모니터링"] = None
    try:
        up = {x["market"].split("-")[1] for x in get("https://api.upbit.com/v1/market/all", params={"is_details": "true"}).json() if (x.get("market_event") or {}).get("warning")}
        src["업비트 유의"] = len(up)
    except Exception as e:
        log("  업비트 유의 실패", repr(e)[:150]); up = set(); src["업비트 유의"] = None
    for t in ids:
        w = ["바이낸스 모니터링 태그 (상장폐지 위험 관찰)"] * (base(t) in mon) + ["업비트 거래유의종목"] * (base(t) in up)
        if w:
            X[t] = w
    return X, {}, {}, src


def pack(o):
    """카드용으로 줄이기: 사유 글자는 한 번만 저장하고 종목마다 번호로 적는다"""
    t = {}
    ix = lambda L: [t.setdefault(s, len(t)) for s in L]
    z = {k: {a: {c: ix(v) for c, v in o[k][a].items()} for a in ("x", "w", "g") if o[k].get(a)} | ({"c": o[k]["c"]} if o[k].get("c") else {}) for k in ("kr", "us", "crypto") if o.get(k)}
    return {"at": o.get("at"), "t": list(t), **z}


def main(force=False):
    p = DATA / "risk.json"
    try:
        old = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        old = {}
    now = datetime.now(KST)
    if not force and old.get("day") == f"{now:%Y-%m-%d}" and old.get("v") == VER and not old.get("retry"):
        log("위험 종목: 오늘 이미 확인함")
        return
    out = {"v": VER, "day": f"{now:%Y-%m-%d}", "at": f"{now:%m-%d %H:%M}", "retry": False}
    for k, f in (("kr", kr), ("us", us), ("crypto", crypto)):
        try:
            x, w, g, src = f()
            log("위험 종목", k, len(x), "주의", len(w), src, Counter(re.split(r"[:(\d]", s)[0].strip() for v in x.values() for s in v).most_common(16))
            if any(v is None or v == 0 for v in src.values()) and old.get(k) and k in old:  # 출처 하나라도 비면 이전 결과를 쓰고 다음 수집 때 다시
                bad = [n for n, v in src.items() if not v]
                log("  빈 출처", bad)
                out["retry"] = True
                if len(x) < .8 * len(old[k]["x"]):
                    out[k] = old[k]
                    out["retry"] = True
                    continue
            out[k] = {"x": x, "w": w, "g": g}
            if k == "kr":
                out[k]["c"] = {t: v for t, v in CAN.items() if v != [None, None]}
                log("  이익 증가율", len(out[k]["c"]), "분기", sum(v[0] is not None for v in CAN.values()))
        except Exception as e:
            log("위험 종목 실패", k, repr(e)[:200])
            out["retry"] = True
            if old.get(k):
                out[k] = old[k]
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    try:  # 카드는 meta.json 안의 risk를 읽는다
        mp = DATA / "meta.json"
        meta = json.loads(mp.read_text(encoding="utf-8"))
        meta["risk"] = pack(out)
        mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        log("meta에 넣기 실패", repr(e)[:150])
    log("risk.json", p.stat().st_size)


if __name__ == "__main__":
    main("force" in sys.argv)
