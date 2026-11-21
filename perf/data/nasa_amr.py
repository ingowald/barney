"""nasa_amr.py CART.hdf5 OUT.amr COMPONENT [--maxlevel=N]

One field of a LAVA Cartesian AMR snapshot (Chombo HDF5) as barney/ANARI
'blockStructured' data: every box of every level (8^3 interior cells, ghost layer
dropped), level 0 coarsest, refinement ratio 2. LAVA writes leaf-only data:
coarse boxes covered by finer levels are absent (e.g. 368 of the 400 level-0
boxes), so ~1 level has data at any point.

File: 8-byte magic 'BNAMR001', uint64 numBlocks, float64 origin[3] (prob_lo),
float64 dx0 (level-0 cell size), int32 blockOrigin[n][3] (level index space),
int32 blockDims[n][3], int32 blockLevel[n], float32 data (blocks concatenated,
x fastest).
"""
import sys, numpy as np, h5py

args = [a for a in sys.argv[1:] if not a.startswith('--')]
src, out, comp = args
maxl = next((int(a.split('=')[1]) for a in sys.argv if a.startswith('--maxlevel=')), None)
f = h5py.File(src, 'r')
names = {f.attrs[k].decode(): int(k.split('_')[1]) for k in f.attrs if k.startswith('component_')}
c = names[comp] if comp in names else int(comp)
NC = int(f.attrs['num_components']); nlev = int(f.attrs['num_levels'])
if maxl is not None: nlev = min(nlev, maxl + 1)
plo = np.array(list(f.attrs['prob_lo']), dtype=np.float64)
dx0 = float(f['level_0'].attrs['dx'])

orgs, dims, levs = [], [], []
nblocks = sum(len(f[f'level_{L}']['boxes']) for L in range(nlev))
with open(out, 'wb') as fo:
    fo.write(b'BNAMR001'); np.array([nblocks], np.uint64).tofile(fo)
    np.concatenate([plo, [dx0]]).astype(np.float64).tofile(fo)
    for L in range(nlev):
        b = f[f'level_{L}']['boxes'][:]
        lo = np.stack([b['lo_i'], b['lo_j'], b['lo_k']], 1).astype(np.int32)
        hi = np.stack([b['hi_i'], b['hi_j'], b['hi_k']], 1).astype(np.int32)
        orgs.append(lo); dims.append(hi - lo + 1); levs.append(np.full(len(b), L, np.int32))
    np.concatenate(orgs).tofile(fo); np.concatenate(dims).tofile(fo); np.concatenate(levs).tofile(fo)
    cells = 0
    for L in range(nlev):
        g = f[f'level_{L}']; d = g['data:datatype=0']; off = g['data:offsets=0'][:]; nb = len(g['boxes'])
        for s in range(0, nb, 8192):
            e = min(nb, s + 8192)
            raw = d[off[s]:off[e]].reshape(e - s, NC, 10, 10, 10)        # [box][comp][k][j][i], 1 ghost
            raw[:, c, 1:9, 1:9, 1:9].astype(np.float32).tofile(fo)       # x fastest
            cells += (e - s) * 512
        print(f'level {L}: {nb} blocks', flush=True)
print(f'{out}: {nblocks} blocks, {cells} cells')
