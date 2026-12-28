import json
from collector import get
L=json.loads(get("https://finance.naver.com/api/sise/etfItemList.nhn",retries=2,timeout=10).content.decode("euc-kr","replace"))["result"]["etfItemList"]
print("N",len(L),list(L[0]))
import re
for t in(3,4,5,7,6):
    X=sorted([x for x in L if x["etfTabCode"]==t and not re.search("레버리지|인버스|커버드콜|2X|선물|채권|국채|혼합|프리미엄|배당귀족",x["itemname"])],key=lambda x:-x["marketSum"]);print("TAB",t,len(X),[(x["itemcode"],x["itemname"],x["marketSum"]) for x in X[:110]])
