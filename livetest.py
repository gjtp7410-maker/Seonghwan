import json, time
import pandas as pd
import live
for k in ("kr", "us", "crypto"):
    j = json.load(open(f"data/{k}.json", encoding="utf-8")); b = pd.DataFrame(j["data"], columns=j["columns"])
    t = time.time()
    try:
        l = live.FETCH[k](); d, n = live.merge(k, b, l)
        p = live.PRICE[k]; r = (d[p] / b[p])
        print("LIVE", k, f"{time.time()-t:.1f}s live={len(l)} matched={n}/{len(b)} changed={(r!=1).sum()} ratio_outliers={(~r.between(.4,2.5)).sum()}")
        for c in d.columns:
            if d[c].notna().sum() < b[c].notna().sum(): print("  LOST", c, b[c].notna().sum(), d[c].notna().sum())
        cs = [c for c in ["티커", p, "PER", "PBR", "시총_억", "시총_백만달러", "거래대금_억", "수익률3M", "52주고점대비", "ST일_거리"] if c in d]
        print(b[cs].head(3).to_string()); print(d[cs].head(3).to_string())
    except Exception as e: print("LIVE", k, "FAIL", repr(e))
from streamlit.testing.v1 import AppTest
t = time.time(); at = AppTest.from_file("app.py", default_timeout=180).run()
print("APP exception:", list(at.exception), f"{time.time()-t:.1f}s")
at.button[0].click().run(); print("APP click exception:", list(at.exception))
from playwright.sync_api import sync_playwright
import subprocess
s = subprocess.Popen(["streamlit", "run", "app.py", "--server.headless", "true", "--server.port", "8599"])
time.sleep(6)
with sync_playwright() as pw:
    b = pw.chromium.launch(); g = b.new_page(viewport={"width": 412, "height": 860})
    errs = []; g.on("pageerror", lambda e: errs.append(str(e)))
    def look():
        f = g.wait_for_selector("iframe", timeout=90000).content_frame(); f.wait_for_selector("tbody tr[data-i]", timeout=60000); return f
    g.goto("http://localhost:8599"); f = look(); print("UI upd1", f.inner_text("#upd"), f.inner_text("#cnt"))
    time.sleep(1); g.screenshot(path="shot1.jpg", type="jpeg", quality=45); print("UI iframe box", g.query_selector("iframe").bounding_box())
    f.click('.chip >> nth=0'); print("UI strategy", f.inner_text("#cnt"))
    f.click('tbody tr >> nth=0'); time.sleep(.5); g.screenshot(path="shot2.jpg", type="jpeg", quality=45); f.click('[data-close]')
    time.sleep(12); g.reload(); f = look(); print("UI after reload", f.inner_text("#upd"), "| kept preset:", f.inner_text("#cnt"))
    for m in ("us", "crypto"):
        f.click(f'#seg [data-m={m}]'); time.sleep(1); print("UI", m, f.inner_text("#upd"), f.inner_text("#cnt"))
    time.sleep(12); g.click("text=시세 새로고침"); time.sleep(25); f = look(); print("UI button", f.inner_text("#upd"))
    print("UI errors", errs)
s.terminate()

import base64
for n in (1, 2): print(f"SHOT{n} " + base64.b64encode(open(f"shot{n}.jpg","rb").read()).decode())
