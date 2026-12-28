import json
from concurrent.futures import ThreadPoolExecutor
from collector import fchart
L={'114800':'KODEX 인버스','252670':'KODEX 200선물인버스2X','251340':'KODEX 코스닥150선물인버스','261240':'KODEX 미국달러선물','132030':'KODEX 골드선물(H)','143850':'TIGER 미국S&P500선물(H)','133690':'TIGER 미국나스닥100','360750':'TIGER 미국S&P500','148070':'KIWOOM 국고채10년','153130':'KODEX 단기채권','069500':'KODEX 200','130680':'TIGER 원유선물','411060':'ACE KRX금현물','305080':'TIGER 미국채10년선물'}
def f(c):
    try: x=fchart(c,'day',2600);return c,{'n':L[c],'d':x.date.astype(int).tolist(),'o':x.open.tolist(),'c':x.close.tolist(),'v':x.volume.tolist()}
    except Exception as e: print(c,repr(e)[:200]);return c,None
with ThreadPoolExecutor(4) as p: R=dict(p.map(f,L))
print({k:(v['n'],len(v['d']),v['d'][0],v['c'][-1]) for k,v in R.items() if v});json.dump(R,open('etf.json','w'),ensure_ascii=False)
