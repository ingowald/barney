"""treelet_sim.py DUMPDIR [T...]: SOL model of treelet-scheduled traversal from real paths.
Paths/tree: BARNEY_TRAV_PATHDUMP build with BN_PATH_DUMP / BN_PATH_DUMP_FIRST / BN_WIDE_DUMP
(RESULTS.md round 16). Items = node visits + leaf visits (one unit of work each).
Baseline: lock-step warps of 32 consecutive rays (warp cost = max items of its rays).
Treelet: round k runs every live ray's k-th segment (maximal run of items in one treelet of
one instance walk); a round groups segments by treelet into warps of 32 (cost = max seg len;
segments sorted by length within a treelet = best packing)."""
import numpy as np, sys, glob, heapq
D=sys.argv[1]; LEAF=np.uint32(0x80000000)
wf=glob.glob(D+'/wide_*.bin'); assert len(wf)==1, wf
raw=np.fromfile(wf[0],dtype=np.uint32).reshape(-1,8,4); N=raw.shape[0]
refs=raw[np.arange(N),6^(np.arange(N)&7)]                     # [N,4] child refs
isin=(refs & LEAF)==0
lk=refs[~isin]; lp=np.nonzero(~isin)[0]                        # leaf ref -> parent node
o=np.argsort(lk); leafKey=lk[o]; leafPar=lp[o]

def load(f):
    hd=np.fromfile(f,dtype=np.uint32,count=2); R,L=int(hd[0]),int(hd[1])
    a=np.fromfile(f,dtype=np.uint32,offset=8); ln=a[:R].astype(np.int64); buf=a[R:].reshape(R,L)
    print(f'{f}: {int((ln>0).sum())} rays, {int((ln>L).sum())} truncated', flush=True)
    ln=np.minimum(ln,L)
    valid=np.arange(L)[None,:]<ln[:,None]
    mark=(buf==0xffffffff)&valid
    tidw=np.zeros_like(mark); tidw[:,1:]=mark[:,:-1]           # word after a marker = tree id
    inst=np.cumsum(mark,axis=1)
    keep=valid&~mark&~tidw
    ray,col=np.nonzero(keep)
    return ray.astype(np.int64), buf[ray,col], inst[ray,col]

files=sorted(glob.glob(D+'/path_*.bin'))
gens=[load(f) for f in files]
cnt=np.zeros(N,np.int64)
for ray,ref,inst in gens:
    m=(ref & LEAF)==0; np.add.at(cnt,ref[m].astype(np.int64),1)

def treelets(T):
    tid=np.full(N,-1,np.int64); nt=0; roots=[0]
    while roots:
        r=roots.pop()
        if tid[r]>=0: continue
        h=[(-cnt[r],r)]; size=0
        while h and size<T:
            _,x=heapq.heappop(h)
            if tid[x]>=0: continue
            tid[x]=nt; size+=1
            for k in range(4):
                c=int(refs[x,k])
                if isin[x,k] and 0<c<N and tid[c]<0 and cnt[c]>0: heapq.heappush(h,(-cnt[c],c))
        for _,x in h:
            if tid[x]<0: roots.append(x)
        nt+=1
    rest=np.nonzero(tid<0)[0]; tid[rest]=nt+np.arange(len(rest)); return tid

def simulate(ray,ref,inst,tid):
    isl=(ref & LEAF)!=0
    node=ref.astype(np.int64).copy()
    node[isl]=leafPar[np.searchsorted(leafKey,ref[isl])]
    t=tid[node]
    n=len(ray)
    new=np.ones(n,bool); new[1:]=(ray[1:]!=ray[:-1])|(inst[1:]!=inst[:-1])|(t[1:]!=t[:-1])
    seg=np.cumsum(new)-1
    segRay=ray[new]; segT=t[new]; segLen=np.bincount(seg)
    # k = index of the segment within its ray
    first=np.ones(len(segRay),bool); first[1:]=segRay[1:]!=segRay[:-1]
    idx=np.arange(len(segRay)); start=np.maximum.accumulate(np.where(first,idx,0)); k=idx-start
    items=n
    # lock-step baseline
    perRay=np.bincount(ray); w=np.arange(len(perRay))//32
    base=np.zeros(w.max()+1,np.int64); np.maximum.at(base,w,perRay); base_cost=base.sum()
    # treelet rounds: sort by (k, treelet, -len); first of every 32 in a group pays
    o=np.lexsort((-segLen,segT,k)); K=k[o]; TT=segT[o]; LL=segLen[o]
    g=np.ones(len(o),bool); g[1:]=(K[1:]!=K[:-1])|(TT[1:]!=TT[:-1])
    gi=np.arange(len(o)); gs=np.maximum.accumulate(np.where(g,gi,0)); rank=gi-gs
    lead=(rank%32)==0
    cost=LL[lead].sum(); warps=lead.sum()
    return dict(items=items,rays=len(perRay[perRay>0]),base_eff=items/(32*base_cost),base_cost=base_cost,
                tl_eff=items/(32*cost),tl_cost=cost,segs=len(segRay)/len(perRay[perRay>0]),
                seglen=items/len(segRay),fill=len(o)/(32*warps),rounds=int(k.max())+1,
                rays_per_tl=len(o)/g.sum())

for T in [int(x) for x in (sys.argv[2:] or ['16','64','256','1024'])]:
    tid=treelets(T)
    for gn,(ray,ref,inst) in enumerate(gens):
        r=simulate(ray,ref,inst,tid)
        print(f"T={T:5d} ({T*128/1024:6.1f} KB) gen{gn}: items/ray {r['items']/r['rays']:5.1f} | "
              f"lock-step lane-eff {100*r['base_eff']:5.1f}% | treelet lane-eff {100*r['tl_eff']:5.1f}% "
              f"(warp fill {100*r['fill']:5.1f}%, segs/treelet/round {r['rays_per_tl']:7.1f}) | "
              f"warp-steps lock-step/treelet {r['base_cost']/r['tl_cost']:4.2f}x | "
              f"segs/ray {r['segs']:4.1f} items/seg {r['seglen']:4.1f} rounds {r['rounds']}",flush=True)
