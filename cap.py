import pandas as pd, io, requests, json, time
from concurrent.futures import ThreadPoolExecutor
K = json.load(open("fk.json")); U = "https://huggingface.co/datasets/eddmpython/dartlab-data/resolve/main/dart/finance/%s.parquet"
C = ["rcept_no", "reprt_code", "bsns_year", "sj_div", "account_id", "account_nm", "thstrm_nm", "thstrm_amount", "frmtrm_amount", "thstrm_add_amount", "frmtrm_q_amount", "frmtrm_add_amount", "fs_div", "ord"]
S = requests.Session()
def pick(d):
    n = d.account_nm.fillna("").str.replace(r"[\s\d.ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩIVX]+", "", regex=True); i = d.account_id.fillna("")
    t = pd.Series("", index=d.index)
    t[i.str.contains(r"_Revenue$") | n.str.fullmatch(r"(매출액|수익\(매출액\)|매출|영업수익|매출및지분법손익|매출액\(영업수익\))")] = "s"
    t[i.str.contains(r"OperatingIncomeLoss$") | n.str.fullmatch(r"영업이익(\(손실\))?|영업손익|영업손실")] = "o"
    t[i.str.contains(r"_ProfitLoss$") | n.str.fullmatch(r"(당기|분기|반기|연결당기|연결분기|연결반기)순(이익|손익|손실)(\(손실\))?")] = "n"
    t[i.str.contains(r"_BasicEarningsLossPerShare$")] = "e"
    t[i.str.contains(r"_GrossProfit$") | n.str.fullmatch(r"매출총이익(\(손실\))?")] = "g"
    b = d.sj_div.eq("BS"); t[b] = ""
    t[b & (i.str.contains(r"_Equity$") | n.str.fullmatch(r"자본총계"))] = "q"
    t[b & (i.str.contains(r"_Assets$") | n.str.fullmatch(r"자산총계"))] = "a"
    t[b & (i.str.contains(r"_Liabilities$") | n.str.fullmatch(r"부채총계"))] = "l"
    b = d.sj_div.eq("CF"); t[b] = ""
    t[b & (i.str.contains(r"CashFlowsFromUsedInOperatingActivities$") | n.str.fullmatch(r"영업활동(으로인한|으로부터의|)?현금흐름"))] = "c"; return t
def one(k):
    for a in range(4):
        try:
            r = S.get(U % k, timeout=90)
            if r.status_code == 404: return k, None
            r.raise_for_status(); d = pd.read_parquet(io.BytesIO(r.content)); break
        except Exception as e: er = e; time.sleep(3 * (a + 1))
    else: return k, repr(er)[:80]
    if "sj_div" not in d: return k, None
    d = d[d.sj_div.isin(["IS", "CIS", "BS", "CF"])]; d = d.reindex(columns=C).copy(); d["t"] = pick(d); d = d[d.t != ""]
    if not len(d): return k, None
    d["f"] = (d.fs_div != "CFS").astype(int); d["z"] = (d.sj_div != "IS").astype(int); d["ord"] = pd.to_numeric(d["ord"], errors="coerce")
    d = d.sort_values(["bsns_year", "reprt_code", "t", "f", "z", "ord"]).drop_duplicates(["bsns_year", "reprt_code", "t"])
    d.insert(0, "k", k); return k, d[["k", "bsns_year", "reprt_code", "t", "fs_div", "rcept_no", "thstrm_nm", "thstrm_amount", "frmtrm_amount", "thstrm_add_amount", "frmtrm_q_amount", "frmtrm_add_amount"]]
def safe(k):
    try: return one(k)
    except Exception as e: return k, repr(e)[:80]
with ThreadPoolExecutor(12) as p: R = list(p.map(safe, K))
ok = [x for _, x in R if isinstance(x, pd.DataFrame)]; print("종목", len(K), "받음", len(ok), "없음", sum(x is None for _, x in R), "실패", [k for k, x in R if isinstance(x, str)][:10])
D = pd.concat(ok); print(D.shape, D.groupby("bsns_year").k.nunique().to_dict(), D.t.value_counts().to_dict()); D.to_csv("cap_fin.csv.gz", index=False)

json.dump([k for k, x in R if x is None], open("cap_none.json", "w"))
import collections; print("파일 없음 예", [k for k, x in R if x is None][:20])
