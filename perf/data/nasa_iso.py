"""nasa_iso.py CART.hdf5 OUT.tri COMPONENT ISO [ISO...] [--levels a-b]

Isosurfaces of a LAVA Cartesian AMR snapshot (Chombo HDF5: level_N/boxes, 8^3-cell boxes,
one ghost layer, components in root attrs component_<c>) as a triangle soup for barney_bench.

Per level, vectorized marching tetrahedra (6 tets per cell, Kuhn split) on the cell
centres; each box handles the cells whose low corner is one of its own 8^3 cells (the
ghost layer closes the gap to the next box). Cells covered by the next finer level
are skipped, so overlapping levels do not double the surface (coarse-fine seams may
leave cracks, irrelevant for a ray tracing benchmark).

Output: uint64 triangle count, then float32 [T][3][3] world-space vertices.
"""
import sys, time, numpy as np, h5py

args = [a for a in sys.argv[1:] if not a.startswith('--')]
src, out, comp = args[0], args[1], args[2]
isos = [float(v) for v in args[3:]]
lv = next((a.split('=')[1] for a in sys.argv if a.startswith('--levels=')), None)

f = h5py.File(src, 'r')
names = {f.attrs[k].decode(): int(k.split('_')[1]) for k in f.attrs if k.startswith('component_')}
c = names[comp] if comp in names else int(comp)
nlev = int(f.attrs['num_levels'])
lo_lev, hi_lev = (0, nlev - 1) if lv is None else map(int, lv.split('-'))
plo = np.array(list(f.attrs['prob_lo']), dtype=np.float64)
NC = int(f.attrs['num_components'])

# Kuhn decomposition: tet = (0, e_a, e_a+e_b, 7) for each axis order (a, b, c)
E = {'x': (0, 0, 1), 'y': (0, 1, 0), 'z': (1, 0, 0)}           # offsets in (k, j, i)
tets = []
for a, b in [('x', 'y'), ('x', 'z'), ('y', 'x'), ('y', 'z'), ('z', 'x'), ('z', 'y')]:
    ea, eb = np.array(E[a]), np.array(E[b])
    tets.append([np.zeros(3, int), ea, ea + eb, np.ones(3, int)])
tets = np.array(tets)                                            # [6][4][3] (dk, dj, di)

def boxes_of(L):
    b = f[f'level_{L}']['boxes'][:]
    return np.stack([b['lo_i'], b['lo_j'], b['lo_k'], b['hi_i'], b['hi_j'], b['hi_k']], 1).astype(np.int64)

def covered_keys(L):
    """coarse cells (level L) covered by level L+1 boxes, as sorted int64 keys"""
    if L + 1 >= nlev: return None
    r = int(f[f'level_{L}'].attrs['ref_ratio'])
    fb = boxes_of(L + 1)
    lo = fb[:, :3] // r; hi = fb[:, 3:] // r
    ext = hi - lo + 1
    if np.all(ext == ext[0]):
        n = ext[0]
        g = np.stack(np.meshgrid(np.arange(n[0]), np.arange(n[1]), np.arange(n[2]), indexing='ij'), -1).reshape(-1, 3)
        cells = (lo[:, None, :] + g[None]).reshape(-1, 3)
    else:
        cells = np.concatenate([np.stack(np.meshgrid(*[np.arange(l, h + 1) for l, h in zip(a, b)], indexing='ij'), -1).reshape(-1, 3)
                                for a, b in zip(lo, hi)])
    return np.unique(key(cells))

KB = np.int64(1) << 21
def key(ijk): return (ijk[..., 0] * KB + ijk[..., 1]) * KB + ijk[..., 2]

def tris_for(V, P, iso, active):
    """V [n][4] values, P [n][4][3] positions of active tets -> triangles [m][3][3]"""
    V = V[active]; P = P[active]
    inside = V > iso
    cnt = inside.sum(1)
    out = []
    def lerp(a, b):
        va, vb = V[sel, a], V[sel, b]
        t = ((iso - va) / (vb - va))[:, None]
        return P[sel, a] + t * (P[sel, b] - P[sel, a])
    # one vertex on its own side (cnt 1 or 3): one triangle
    for lone in range(4):
        others = [o for o in range(4) if o != lone]
        sel = ((cnt == 1) & inside[:, lone]) | ((cnt == 3) & ~inside[:, lone])
        if sel.any():
            out.append(np.stack([lerp(lone, o) for o in others], 1))
    # two and two: a quad = two triangles
    for a, b in [(0, 1), (0, 2), (0, 3)]:
        c_, d_ = [o for o in range(4) if o not in (a, b)]
        sel = (cnt == 2) & inside[:, a] & inside[:, b]
        sel |= (cnt == 2) & ~inside[:, a] & ~inside[:, b]
        if sel.any():
            p0, p1, p2, p3 = lerp(a, c_), lerp(a, d_), lerp(b, d_), lerp(b, c_)
            out.append(np.stack([p0, p1, p2], 1)); out.append(np.stack([p0, p2, p3], 1))
    return np.concatenate(out) if out else np.zeros((0, 3, 3))

chunks = []; total = 0; t0 = time.time()
for L in range(lo_lev, hi_lev + 1):
    g = f[f'level_{L}']; d = g['data:datatype=0']; off = g['data:offsets=0'][:]
    dx = float(g.attrs['dx']); bx = boxes_of(L); nb = len(bx)
    cov = covered_keys(L)
    nL = 0
    for s in range(0, nb, 4096):
        e = min(nb, s + 4096)
        raw = d[off[s]:off[e]].reshape(e - s, NC, 10, 10, 10)    # [box][comp][k][j][i]
        Vb = raw[:, c].astype(np.float32)
        lo = bx[s:e, :3]                                         # (i, j, k)
        # cells whose low corner is (k, j, i) in 1..8 of the ghosted array
        kk, jj, ii = np.meshgrid(np.arange(1, 9), np.arange(1, 9), np.arange(1, 9), indexing='ij')
        cell_ijk = np.stack([lo[:, None, None, None, 0] + ii - 1, lo[:, None, None, None, 1] + jj - 1,
                             lo[:, None, None, None, 2] + kk - 1], -1)          # [b][8][8][8][3]
        keep = np.ones(cell_ijk.shape[:-1], bool)
        if cov is not None:
            k_ = key(cell_ijk).ravel()
            pos = np.searchsorted(cov, k_); pos[pos >= len(cov)] = 0
            keep = ~(cov[pos] == k_).reshape(keep.shape)
        for iso in isos:
            for t in tets:
                V = np.stack([Vb[:, kk + dk, jj + dj, ii + di] for dk, dj, di in t], -1)   # [b][8][8][8][4]
                hi_ = (V > iso)
                act = keep & hi_.any(-1) & ~hi_.all(-1)
                if not act.any(): continue
                P = np.stack([np.stack([plo[0] + (cell_ijk[..., 0] + di + 0.5) * dx,
                                        plo[1] + (cell_ijk[..., 1] + dj + 0.5) * dx,
                                        plo[2] + (cell_ijk[..., 2] + dk + 0.5) * dx], -1)
                              for dk, dj, di in t], -2)                                    # [b][8][8][8][4][3]
                tr = tris_for(V.reshape(-1, 4), P.reshape(-1, 4, 3), iso, act.ravel())
                if len(tr): chunks.append(tr.astype(np.float32)); nL += len(tr)
    total += nL
    print(f'level {L}: {nb} boxes, {nL} triangles ({time.time()-t0:.0f} s)', flush=True)

with open(out, 'wb') as fo:
    np.array([total], dtype=np.uint64).tofile(fo)
    for ch in chunks: ch.tofile(fo)
print(f'{out}: {total} triangles')
