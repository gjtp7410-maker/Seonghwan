import json
from collector import get
h={"User-Agent":"Mozilla/5.0","Accept":"application/json"}
import inspect,collector
r=collector.requests.get("https://api.nasdaq.com/api/screener/stocks?tableonly=true&download=true",headers=h,timeout=60).json()["data"]["rows"]
print(len(r),r[0].keys());json.dump([[x["symbol"].strip(),x.get("sector"),x.get("industry"),x.get("name")] for x in r],open("ind.json","w"),ensure_ascii=False)
