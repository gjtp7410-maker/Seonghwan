import json,collections,re,requests,risk
B="https://kind.krx.co.kr/investwarn/"
for p in("hwangiissue.do?method=searchHwangiIssueMain","investattentEmbezzlement.do?method=searchInvestAttentEmbezzlementMain"):
    t=requests.get(B+p,headers=risk.KH).text
    print(p,[x for x in re.findall(r"[\"']((?:search|invest|hwangi)\w*?(?:Sub|sub|List))[\"']",t)][:12]);[print("  ",re.sub(r"\s+"," ",x)[:500]) for x in re.findall(r"function fnPageGo.*?\n\t?\}|function fnOrder.*?\n\t?\}|function fnSearch\(\).*?\n\t?\}",t,flags=re.S)[:3]]
for a in(("hwangiissue.do","searchHwangiIssueSub","hwangiissue_sub",{}),("investattentEmbezzlement.do","searchInvestAttentEmbezzlementSub","investattentEmbezzlement_sub",dict(tabType="2",fromDate="2025-12-24",toDate="2026-12-24"))):
    z=risk.kind(*a[:3],**a[3]);print(a[1],len(z),z[:4])
risk.main(True)
j=json.load(open("data/risk.json"));k=json.load(open("data/kr.json"));c=k["columns"];D={r[c.index("티커")]:dict(zip(c,r)) for r in k["data"]}
x=j["kr"]["x"];big=sorted(x,key=lambda t:-(D[t]["시총_억"] or 0))
print("큰 회사",[(D[t]["종목"],round(D[t]["시총_억"]),x[t]) for t in big[:45]])
import random;random.seed(2);print("무작위",[(D[t]["종목"],x[t]) for t in random.sample(big,25)])
print("주의",[(D[t]["종목"],v) for t,v in sorted(j["kr"]["w"].items(),key=lambda q:-(D[q[0]]["시총_억"] or 0))[:12]])
print(list(j["us"]["x"].items())[:15],list(j["us"]["w"])[:10]);print(j["crypto"]["x"])
