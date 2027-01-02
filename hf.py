import pandas as pd, io, requests
for repo in ("eddmpython/dartlab-data", "Fundmanager145/dartlab-data", "DaffyDevESP/trading-data"):
    for c in ("005930", "036710"):
        u = f"https://huggingface.co/datasets/{repo}/resolve/main/dart/finance/{c}.parquet"
        try:
            r = requests.get(u, timeout=60); print("##", repo, c, r.status_code, len(r.content))
            if r.status_code != 200: continue
            d = pd.read_parquet(io.BytesIO(r.content)); print(list(d.columns), d.shape); print(d.groupby(["bsns_year", "reprt_code"]).size().unstack().to_string())
            x = d[d.sj_div.isin(["IS", "CIS"]) & d.account_nm.str.replace(" ", "").str.contains("매출액|영업수익|영업이익|당기순이익|분기순이익|반기순이익")]
            print(x[x.bsns_year.astype(str).isin(["2017", "2023"])].drop(columns=[q for q in ("corp_name", "corp_code") if q in x]).head(30).to_string()[:6000])
            break
        except Exception as e: print("##", repo, repr(e)[:200])
    else: continue
    break
