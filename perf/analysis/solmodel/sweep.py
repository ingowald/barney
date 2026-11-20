import sys, importlib.util, numpy as np
sys.argv=[sys.argv[0],sys.argv[1]]
spec=importlib.util.spec_from_file_location('d','designsim.py'); src=open('designsim.py').read()
src=src[:src.index('thr=steps.sum()')]  # library part only
g={}; exec(src,g)
st,nw=g['simulate'](32,0); base=g['cost'](st,nw,g['COST']['cur'])[0]
lean=g['cost'](st,nw,g['COST']['lean'],True)[0]
print(f"{sys.argv[1]}: today(model) {base/1e6:.0f}M  lean+leafq {lean/1e6:.0f}M ({base/lean:.2f}x)")
for C in [64,128]:
    out=[]
    for K in [4,8,16]:
        st,nw=g['simulate'](C,K,nsample=3000)
        t=g['cost'](st,nw,g['COST']['lean'],True)[0]
        out.append(f"K={K}: {t/1e6:5.0f}M ({base/t:.2f}x)")
    print(f"  chunk {C:4d}  "+"  ".join(out))
