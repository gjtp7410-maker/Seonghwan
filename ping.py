from collector import fchart
import time
for k in ("KOSPI", "005930", "340570"):
    try: x = fchart(k, "day", 500); print("OK", k, len(x), x.iloc[-1].tolist())
    except Exception as e: print("실패", k, repr(e)[:160])
    time.sleep(1)
