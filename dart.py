import requests, re
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
for u in ("https://opendart.fss.or.kr/disclosureinfo/fnltt/dwld/main.do", "https://opendart.fss.or.kr/disclosureinfo/fnltt/dwld/list.do"):
    try:
        r = requests.get(u, headers=H, timeout=30); print(u, r.status_code, len(r.text)); t = r.text
        print(sorted(set(re.findall(r"[\w./-]*(?:zip|dwld|download)[\w./?=&-]*", t)))[:60]); i = t.find(".zip"); print(re.sub(r"\s+", " ", t[max(0, i - 1500):i + 500])[:2500])
    except Exception as e: print(u, repr(e)[:200])
