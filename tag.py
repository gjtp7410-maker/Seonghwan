import json,time,collections
from collector import get,requests
z=get("https://www.binance.com/bapi/asset/v2/public/asset-service/product/get-products",params={"includeEtf":"true"}).json()["data"]
B={};[B.setdefault(x["b"],set()).update(x.get("tags") or []) for x in z];print("바이낸스",len(z),len(B));print(collections.Counter(t for v in B.values() for t in v).most_common())
info=get("https://data-api.binance.vision/api/v3/exchangeInfo").json()["symbols"];S=sorted({x["baseAsset"] for x in info if x["quoteAsset"]=="USDT"});print("USDT 코인",len(S),"태그 있음",sum(bool(B.get(s)) for s in S))
def cg(p,**k):
    for a in range(8):
        r=requests.get("https://api.coingecko.com/api/v3/"+p,params=k,timeout=40)
        if r.status_code==200: return r.json()
        print(p,k.get("category"),r.status_code,flush=True);time.sleep(30)
        if r.status_code in(400,404): return None
top={}
for i in range(0,len(S),45):
    j=cg("coins/markets",vs_currency="usd",symbols=",".join(s.lower() for s in S[i:i+45]),include_tokens="top",per_page=250)
    for x in j or []: top.setdefault(x["symbol"].upper(),x["id"])
    time.sleep(13)
print("코인게코",len(top),flush=True)
C=["meme-token","artificial-intelligence","ai-agents","gaming","metaverse","non-fungible-tokens-nft","fan-token","socialfi","oracle","depin","decentralized-finance-defi","stablecoins","payment-solutions","privacy-coins","real-world-assets-rwa","storage","layer-1","layer-2","smart-contract-platform","exchange-based-tokens","infrastructure","entertainment","education","energy","analytics","identity","music","virtual-reality","communication"]
G={}
for c in C:
    ids=[]
    for pg in (1,2):
        j=cg("coins/markets",vs_currency="usd",category=c,per_page=250,page=pg)
        if not j: break
        ids+=[x["id"] for x in j];time.sleep(13)
        if len(j)<250: break
    G[c]=ids;print(c,len(ids),flush=True)
json.dump({"b":{k:sorted(v) for k,v in B.items()},"s":S,"top":top,"g":G},open("ind.json","w"),ensure_ascii=False)
