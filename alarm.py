"""새 매수 신호 알림: 최종 모델 기록에서 오늘 새로 뜬 신호를 찾는다. 사용: python3 alarm.py <data 브랜치 폴더> [YYMMDD]
첫 줄: 신호 / 신호없음 / 휴장 / 실패"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

D, now = Path(sys.argv[1]), datetime.now(timezone(timedelta(hours=9)))
day = datetime.strptime(sys.argv[2], "%y%m%d") if len(sys.argv) > 2 else now
today = int(f"{day:%y%m%d}")
L, meta = (json.loads((D / f"{n}.json").read_text(encoding="utf-8")) for n in ("mine4", "meta"))
new = [p for p in L["log"] if p["s"] == today and not p.get("h")]
for p in new:
    print("신호", p["t"], p["n"], f"종가 {round(p['sp']):,}원", "살 자리 있음" if p.get("k") else "5종목이 다 차서 모델은 안 삼", sep=" | ")
if not new:
    if L.get("day") == today:
        print("신호없음")
    elif meta["kr"]["updated"] >= f"{day:%Y-%m-%d} 15:41" and not (meta.get("mine4") or {}).get("err"):
        print("휴장")  # 마감 뒤에 받았는데 오늘 봉이 없다
    else:
        print("실패 | 국내 데이터", meta["kr"]["updated"], (meta.get("mine4") or {}).get("err") or "")
