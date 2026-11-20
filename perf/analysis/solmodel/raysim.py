"""SOL model of BVH traversal execution, driven by per-ray step counts
(dumped by a BARNEY_TRAV_STATS=1 build). Usage: raysim.py rays/blobs_013.bin"""
import sys, numpy as np
def load(fn):
    with open(fn,'rb') as f:
        n=int(np.frombuffer(f.read(8),np.uint64)[0]); a=np.frombuffer(f.read(),np.uint16).reshape(4,n)
    return a
a=load(sys.argv[1]); flags,inner,leaves,tris=[x.astype(np.int64) for x in a]
act=flags>0; steps=inner+leaves
n=len(steps); nw=n//32
print(f"launch slots {n}  traced {act.sum()}  occlusion {(flags==3).sum()}")
s=steps[act]
for name,v in [('inner',inner[act]),('leaves',leaves[act]),('tris',tris[act]),('steps',s)]:
    print(f"  {name:7s} mean {v.mean():6.2f}  p50 {np.percentile(v,50):5.0f} p90 {np.percentile(v,90):5.0f} p99 {np.percentile(v,99):5.0f} max {v.max()}")
if (flags==3).any():
    for nm,m in [('occl',flags==3),('closest',flags==1)]:
        print(f"  {nm:8s} rays {m.sum():8d} steps mean {steps[m].mean():6.2f}  tris {tris[m].mean():5.2f}")
# 1) tail factor: warp loop runs max(steps) of its group of k rays (launch order)
print("group size k: sum(max over group of k)*k / sum(steps)  (= SIMT loss from ray-length variance)")
for k in [1,2,4,8,16,32]:
    g=steps[:n//k*k].reshape(-1,k).max(1)
    print(f"  k={k:2d}: {g.sum()*k/steps.sum():5.2f}x   loop iterations per group {g.mean():6.2f}")
print(f"  warp loop iterations total (k=32): {steps[:nw*32].reshape(-1,32).max(1).sum()/1e6:.3f}M")
# 2) inner/leaf branch divergence: random order of leaf steps within each ray's sequence
rng=np.random.default_rng(1)
W=steps[:nw*32].reshape(-1,32); L=leaves[:nw*32].reshape(-1,32)
T=W.max(1); itI=itL=0
sub=rng.choice(nw,min(nw,20000),replace=False)
for w in sub:
    tm=T[w]; isI=np.zeros((32,tm),bool); isL=np.zeros((32,tm),bool)
    for l in range(32):
        st=W[w,l]
        if st==0: continue
        seq=np.zeros(st,bool); seq[rng.choice(st,L[w,l],replace=False)]=True
        isL[l,:st]=seq; isI[l,:st]=~seq
    itI+=isI.any(0).sum(); itL+=isL.any(0).sum()
f=nw/len(sub)
print(f"  modelled warp-iterations with inner code {itI*f/1e6:.3f}M, with leaf code {itL*f/1e6:.3f}M")
