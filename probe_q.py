from collector import get
import json
for c in("005930","130580","036800","105560"):
    try:
        f=get(f"https://m.stock.naver.com/api/stock/{c}/finance/quarter",retries=2,timeout=12).json()["financeInfo"]
        print("Q",c,[(t["key"],t["isConsensus"]) for t in f["trTitleList"]],{r["title"]:[(k,v.get("value")) for k,v in r["columns"].items()] for r in f["rowList"] if r["title"] in("영업이익","EPS","당기순이익")})
    except Exception as e: print("Q",c,repr(e)[:200])
