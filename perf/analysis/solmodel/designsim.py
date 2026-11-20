"""Compare traversal execution models on measured per-ray step counts.
Lock-step simulation of warps (vectorized over sampled warps): each lane
owns one ray at a time; per iteration a lane does one step (inner node or
leaf, leaf steps placed at random within the ray's sequence). Cost of an
iteration = sum of the code blocks that at least one lane executes.
Usage: designsim.py rays/blobs_013.bin"""
import sys, numpy as np
def load(fn):
    with open(fn,'rb') as f:
        n=int(np.frombuffer(f.read(8),np.uint64)[0]); a=np.frombuffer(f.read(),np.uint16).reshape(4,n)
    return [x.astype(np.int64) for x in a]
flags,inner,leaves,tris=load(sys.argv[1])
steps=inner+leaves; N=len(steps)

def simulate(C, K, nsample=6000, seed=1):
    """C = rays per warp (consecutive, launch order); K = refill when >= K
    lanes idle (K=0: no refill, C must be 32). Returns per-warp averages."""
    rng=np.random.default_rng(seed)
    nw=N//C; ws=rng.choice(nw,min(nw,nsample),replace=False)
    S=steps[:nw*C].reshape(nw,C)[ws]; L=leaves[:nw*C].reshape(nw,C)[ws]; T=tris[:nw*C].reshape(nw,C)[ws]
    W=len(ws); lanes=32
    rem=np.zeros((W,lanes),np.int64); lrem=np.zeros_like(rem); tpl=np.zeros((W,lanes))  # tris per leaf
    nxt=np.zeros(W,np.int64)
    def give(mask):
        # assign next chunk ray to lanes in mask (per warp, in lane order)
        for_w=np.nonzero(mask.any(1))[0]
        for w in for_w:
            idle=np.nonzero(mask[w])[0]
            k=min(len(idle),C-nxt[w])
            if k<=0: continue
            r=np.arange(nxt[w],nxt[w]+k); l=idle[:k]
            rem[w,l]=S[w,r]; lrem[w,l]=L[w,r]; tpl[w,l]=np.where(L[w,r]>0,T[w,r]/np.maximum(L[w,r],1),0)
            nxt[w]+=k
    give(np.ones((W,lanes),bool))
    st=dict(iters=0,inner=0,leaf=0,refill=0,leafmaxtri=0.,lane_inner=0,lane_leaf=0,refill_lanes=0)
    while True:
        busy=rem>0
        idle=~busy
        can=nxt<C
        if K>0:
            doref=(idle.sum(1)>=K)&can
            # also refill when the whole warp is idle
            doref|=(~busy.any(1))&can
            if doref.any():
                m=idle&doref[:,None]
                st['refill']+=doref.sum(); st['refill_lanes']+=m.sum()
                give(m); busy=rem>0
        alive=busy.any(1)
        if not alive.any(): break
        st['iters']+=alive.sum()
        p=np.where(busy,lrem/np.maximum(rem,1),0)
        isleaf=busy&(rng.random(rem.shape)<p)
        isinner=busy&~isleaf
        st['inner']+=isinner.any(1).sum(); st['leaf']+=isleaf.any(1).sum()
        st['lane_inner']+=isinner.sum(); st['lane_leaf']+=isleaf.sum()
        st['leafmaxtri']+=np.where(isleaf,tpl,0).max(1).sum()
        rem-=busy; lrem-=isleaf
    f=nw/W
    return {k:v*f for k,v in st.items()}, nw

# code-block costs in warp instructions (cur = measured SASS of today's m3; lean = target)
COST=dict(
 cur =dict(head=40, inner=160, leaf_base=60, per_tri=64, init=292, refill=292),
 lean=dict(head=14, inner=110, leaf_base=12, per_tri=42, init=150, refill=150))
LEAF_SCALE=1.630/2.216   # random leaf placement over-counts leaf iterations (validated on blobs gen1)

def cost(st, nw, c, leafq=False, rays_per_warp=32):
    head=st['iters']*c['head']; inner=st['inner']*c['inner']
    if leafq:
        # leaf lanes only append their triangles to a warp queue (~10 instr),
        # triangles are tested in full-warp batches of 32
        leaf=st['leaf']*LEAF_SCALE*10 + (tris.sum()/32)*(c['per_tri']+14)
    else:
        leaf=st['leaf']*LEAF_SCALE*c['leaf_base'] + st['leafmaxtri']*LEAF_SCALE*c['per_tri']
    fixed=nw*c['init'] if st['refill']==0 else st['refill']*c['refill']+nw*c['init']*0.3
    return head+inner+leaf+fixed, dict(head=head,inner=inner,leaf=leaf,fixed=fixed)

thr=steps.sum()
print(f"rays {int((flags>0).sum())}  steps/ray {steps[flags>0].mean():.2f}")
rows=[]
for name,C,K in [('1 ray/lane, 32 rays/warp (today)',32,0),
                 ('chunk 128, refill K=8',128,8),('chunk 128, refill K=16',128,16),
                 ('chunk 256, refill K=8',256,8),('chunk 256, refill K=16',256,16),
                 ('chunk 512, refill K=16',512,16)]:
    st,nw=simulate(C,K)
    simt=(st['lane_inner']+st['lane_leaf'])/(st['iters']*32)
    for cn in ['cur','lean']:
        for lq in ([False,True] if C>32 or cn=='lean' else [False]):
            tot,parts=cost(st,nw,COST[cn],lq)
            rows.append((name,cn,lq,tot,simt,st['iters']))
for name,cn,lq,tot,simt,it in rows:
    print(f"{name:34s} code={cn:4s} leafq={'y' if lq else 'n'}  warp inst {tot/1e6:7.1f}M  step-SIMT {simt*100:5.1f}%  iters {it/1e6:6.3f}M")
