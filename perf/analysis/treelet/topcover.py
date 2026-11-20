"""topcover.py DUMPDIR: share of node visits in the top-T most-visited-connected nodes (one top treelet)"""
import sys
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'treelet_sim.py')).read().split("def simulate")[0])
for T in [256,1024,1536,4096]:
    tid=treelets(T)
    for gn,(ray,ref,inst) in enumerate(gens):
        isl=(ref & LEAF)!=0; node=ref.astype(np.int64).copy(); node[isl]=leafPar[np.searchsorted(leafKey,ref[isl])]
        top=(tid[node]==0)
        print(f'T={T:5d} ({T*128//1024:4d} KB) gen{gn}: inner-node visits in top treelet {100*top[~isl].mean():5.1f}%  all items {100*top.mean():5.1f}%')
