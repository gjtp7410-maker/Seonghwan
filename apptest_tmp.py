from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py", default_timeout=120).run()
assert not at.exception, at.exception
print("tabs:", [t.label for t in at.tabs])
print("captions:", [c.value[:80] for c in at.caption][:4])
print("tables:", len(at.dataframe), [d.value.shape for d in at.dataframe])
for lbl in ["가치주", "고배당", "과매도", "모멘텀", "상승 추세", "고점 대비 급락"]:
    btns = [b for b in at.button if b.label == lbl]
    for b in btns:
        at2 = AppTest.from_file("app.py", default_timeout=120).run()
        [x for x in at2.button if x.key == b.key][0].click().run()
        assert not at2.exception, (lbl, at2.exception)
        print(f"preset {lbl} ({b.key}):", [m.value for m in at2.markdown if "개**" in m.value])
# custom metric
at3 = AppTest.from_file("app.py", default_timeout=120).run()
[x for x in at3.button if x.key == "kr_madd"][0].click().run()
[x for x in at3.text_input if x.key == "kr_me0"][0].input("ROE / PER").run()
assert not at3.exception, at3.exception
print("metric ok, cols has 내지표1:", "내지표1" in at3.dataframe[0].value.columns)
print("ALL OK")
