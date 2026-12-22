"""카드용 빠른 시세 갱신: 수집 데이터(data/)에 현재가를 덮어써 out/에 저장한다. (약 20초)"""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import live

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
    df = df.round({c: 10 if c in ("현재가", "고가24H", "저가24H") else 4 for c in df.select_dtypes("number")})
    df.to_json(OUT / f"{k}.json", orient="split", index=False, force_ascii=False, double_precision=10)
    return k, m


with ThreadPoolExecutor(max_workers=3) as ex:
    res = dict(ex.map(one, ("kr", "us", "crypto")))
for k in ("kr", "us", "crypto"):  # 보유 탭용 고점 기록은 그대로 전달
    f = SRC / f"peaks_{k}.json"
    if f.exists():
        (OUT / f.name).write_bytes(f.read_bytes())
(OUT / "meta.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
raise SystemExit(0 if any(m.get("live") for m in res.values()) else 1)
