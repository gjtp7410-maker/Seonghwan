import requests,json,re,time
H={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36"}
def p(n,u,m="get",k=700,enc=None,**kw):
    try:
        t=time.time();r=getattr(requests,m)(u,headers={**H,**kw.pop("h",{})},timeout=20,**kw)
        if enc: r.encoding=enc
        print("\n####",n,r.status_code,len(r.content),round(time.time()-t,1));x=re.sub(r"\s+"," ",re.sub(r"<script.*?</script>|<style.*?</style>","",r.text,flags=re.S));print(x[:k]);return r
    except Exception as e: print("\n####",n,"X",repr(e)[:200])

K={"Referer":"https://kind.krx.co.kr/","X-Requested-With":"XMLHttpRequest"}
B="https://kind.krx.co.kr"
import collections
def rows(t):
    o=[]
    for tr in re.findall(r"<tr.*?</tr>",t,flags=re.S):
        td=[re.sub(r"\s+"," ",re.sub(r"<[^>]+>","",x)).strip() for x in re.findall(r"<td.*?</td>",tr,flags=re.S)]
        if td:o.append(td+[re.findall(r"companysummary_open\('(\w+)'\)",tr)[:1]])
    return o
r=requests.post(B+"/investwarn/adminissue.do",headers={**H,**K},data={"method":"searchAdminIssueSub","currentPageSize":"3000","pageIndex":"1","orderMode":"1","orderStat":"D","forward":"adminissue_sub","marketType":""});R=rows(r.text);print("관리",len(R),R[:2]);print(collections.Counter(x[2] for x in R).most_common(60))
r=requests.post(B+"/investwarn/undisclosure.do",headers={**H,**K},data={"method":"searchUnfaithfulDisclosureCorpSub","currentPageSize":"3000","pageIndex":"1","orderMode":"1","orderStat":"D","forward":"undisclosure_sub","marketType":"","fromDate":"2025-12-24","toDate":"2026-12-24"});R=rows(r.text);print("불성실",len(R));[print(x) for x in R[:6]]
for u in("/investwarn/hwangiissue.do?method=searchHwangiIssueMain","/investwarn/investattentEmbezzlement.do?method=searchInvestAttentEmbezzlementMain","/investwarn/investattentLargeShareChange.do?method=searchInvestAttentLargeShareChangeMain","/investwarn/investattentwarnrisky.do?method=investattentwarnriskyMain","/corpgeneral/delistRealInvstg.do?method=searchDelistRealInvstgMain","/investwarn/delListDelibRec.do?method=searchDelListDelibRecMain"):
    r=requests.get(B+u,headers=H);t=r.text;print("\n@@",u,len(t),re.findall(r"<title>(.*?)</title>",t,flags=re.S)[:1])
    f=re.findall(r"<form.*?</form>",t,flags=re.S)
    for x in f:
        a=re.findall(r'name="(\w+)"[^>]*?value="([^"]*)"',x)+[(b,a) for a,b in re.findall(r'value="([^"]*)"[^>]*?name="(\w+)"',x)]
        if any(k=="method" for k,_ in a): print(re.findall(r'<form[^>]*>',x)[:1],a[:30])
    print(re.findall(r"(?:method\.value|\.method\.value|method)\s*=\s*[\"'](\w+)[\"']",t)[:8],[re.sub(r"\s+"," ",x)[:300] for x in re.findall(r"function fnSearch.*?\}",t,flags=re.S)[:2]])
j=requests.get("https://m.stock.naver.com/api/stocks/marketValue/KOSDAQ",params={"page":15,"pageSize":3},headers=H).json();print(json.dumps(j["stocks"][0],ensure_ascii=False)[:1500])
j=requests.get("https://m.stock.naver.com/api/stock/011000/finance/annual",headers=H).json()["financeInfo"];print(j["trTitleList"],list(j["rowList"][1]["columns"].items()))
for c in("222420","001440"):
  for u in(f"https://m.stock.naver.com/api/stock/{c}/finance/summary",f"https://stock.naver.com/api/domestic/detail/{c}/finance",f"https://navercomp.wisereport.co.kr/v2/company/c1010001.aspx?cmp_cd={c}"):
    p(u,u,k=500)
