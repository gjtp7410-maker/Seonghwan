import json,time,themes
t=time.time(); r=themes.build(); print("sec",round(time.time()-t,1))
L=themes.etf_list()
for x in r["list"]: print(x["k"],x["p"],x["n"],x["en"],x["cap"],x["r"],x["s"],x["st"],x["h"][:5],[y[1] for y in x["x"]],sep="|")
import re
u=[x for x in L if not any(re.search(i,x["itemname"]) for _,i,_,_ in themes.THEMES)]
print("unmatched",[(x["itemname"],x["marketSum"]) for x in sorted(u,key=lambda x:-x["marketSum"])[:40]])
print("JSON:"+json.dumps(r,ensure_ascii=False,separators=(",",":")))
