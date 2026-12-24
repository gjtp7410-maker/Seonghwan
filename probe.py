import json,risk,requests
risk.main(True)
j=json.load(open("data/risk.json"));k=json.load(open("data/kr.json"));c=k["columns"];D={r[c.index("티커")]:dict(zip(c,r)) for r in k["data"]}
x=j["kr"]["x"];q=[t for t,v in x.items() if any("잠식" in s and "관리" not in s and "환기" not in s for s in v)];print("재무로만 잠식",len(q),"관리·환기에 잠식",sum(any("잠식" in s and("관리" in s or "환기" in s) for s in v) for v in x.values()))
for t in sorted(q,key=lambda t:-(D[t]["시총_억"] or 0))[:40]:
    f=requests.get(f"https://m.stock.naver.com/api/stock/{t}/finance/annual",headers=risk.UA).json()["financeInfo"];ks=sorted(a["key"] for a in f["trTitleList"] if a["isConsensus"]=="N");R={r["title"]:[(r["columns"].get(z) or {}).get("value") for z in ks] for r in f["rowList"]}
    print(D[t]["종목"],D[t]["PBR"],ks,"유보",R["유보율"],"BPS",R["BPS"],"부채",R["부채비율"],x[t])
print("잠식 아닌데 관리 잠식",[(D[t]["종목"],v) for t,v in x.items() if any("관리" in s and "잠식" in s for s in v)][:12])
print("짐",len(json.dumps(risk.pack(j),ensure_ascii=False,separators=(",",":"))),len(x),sum(any("3년 연속" in s for s in v) and len(v)==1 for v in x.values()))
