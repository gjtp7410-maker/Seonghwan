"""예약 실행 때 무엇을 받을지 고른다. 코인은 늘 받는다. 국내·미국은 장중과, 마지막 장의 마감 뒤 신호를 아직 적지 못했을 때 받는다"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


def due(key, now, day):
    """now = 그 시장의 현지 시각, day = 신호를 마지막으로 적은 날(yymmdd)"""
    o, c = ((9, 0), (15, 41)) if key == "kr" else ((9, 30), (16, 15))
    t = (now.hour, now.minute)
    if now.weekday() < 5 and o <= t < c:
        return True
    d = now if t >= c else now - timedelta(days=1)  # 마지막으로 장이 끝난 평일
    while d.weekday() > 4:
        d -= timedelta(days=1)
    return int(f"{d:%y%m%d}") > (day or 0)


def main():
    def day(f):
        try:
            return json.loads((Path("data") / f).read_text(encoding="utf-8")).get("day")
        except Exception:
            return None

    now = datetime.now(timezone.utc)
    T = [k for k, z, f in (("kr", "Asia/Seoul", "mine4.json"), ("us", "America/New_York", "model_us.json")) if due(k, now.astimezone(ZoneInfo(z)), day(f))]
    print(" ".join(T + ["crypto"]))


if __name__ == "__main__":
    main()
