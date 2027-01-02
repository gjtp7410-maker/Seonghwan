src=open('m3.py').read();a,b=src.split("# 순위로 사는 방법");pre=a.split("S={};d=C-PC")[0]
exec(pre+"W=SETS['흥+흉 다']\n#"+b.split("if __name__")[0])
for n,sc in SC.items():
    rl(n+' 10종목',sc);rl('   20종목',sc,n=20);rl('   시총 400위 안 10',sc,big=400);rl('   운 업종 10',sc,luck=True);rl('   운+지수200일선 10',sc,luck=True,idx=True);rl('   지수200일선 10',sc,idx=True)
