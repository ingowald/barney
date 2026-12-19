# bd_optims: trace optimizations on top of opt/trace-sol (5400f72)

This branch is now based on your 5400f72 (rounds 20-26). The earlier bd_optims commit on c6b2b33 is the first parent of the merge,
so `git merge bd_optims` from your branch brings in only our changes.

Same harness as before: run `perf/scripts/build_all.sh`, then `varab.sh opt "512x256 2800x1400"`. `build_all.sh` applies
`perf/patches/cubql_w9d_pf.patch` to the cuBQL submodule once. barney does not compile without it, because the generic two-level
kernels pass an extra `w9dPf` argument. If you build by hand, apply it yourself with `patch -p1 < perf/patches/cubql_w9d_pf.patch`
from the barney root.

## Results

Blobs on one GB200: 1080p, 1 spp, ms/frame, median of 5 x 20 frames, all from the same run.

| build | 4.2M | 125M |
|---|---|---|
| 5400f72 (your latest) | 3.203 | 5.356 |
| bd_optims | 1.398 | 2.077 |
| speedup | 2.29x | 2.58x |

Other scenes at 512x256, ms/frame:

| scene | 5400f72 | bd_optims |
|---|---|---|
| instances | 2.88 | 1.53 |
| mixed | 6.21 | 4.83 |
| alpha | 9.96 | 6.54 |
| spheres | 5.20 | 4.10 |
| volume | 3.76 | 2.83 |

- Alpha needs at least 7 reps with the node otherwise idle, because busy neighbour GPUs add 2-17% outliers.
- `validate.sh` passes 78/78 against li_p1.
- Image differences from 5400f72 are closest-hit ties and the different BVH, all at noise level.

## Port notes (vs 5400f72)

- `BARNEY_RAY32` defaults to 0 (Ray.h).
  - Our 32-B hot records plus PathState are 0.2-0.4% faster on every scene, and 2% faster on volume.
  - Your 160-B layout still builds and validates with `-DBARNEY_RAY32=1`.
- Our any-hit shadow kernels are renamed `m19`, `m19q` and `m19qq`, because your AMR kernels own m16/m17/m18.
  - A mode-18 w3b/w4b reset was added (`RTC_W3B_RESET`).
  - Mode 18 and the AMR paths are untested: we did not have the prepare_nasa.sh data.

## Where the time goes now

One blobs frame, from nsys, in us since frame start:

| step | 4.2M | 125M |
|---|---|---|
| generateRays | 0-21 | 0-21 |
| gen 0 | ray-raster (k_binWarp2 180, k_big2 2), then shadeFusedG0 with the resolve fused in, 139: 347 sequential | m3q 579, shadeG0 overlapping its tail |
| gen 1 | m3rq 860, PDL shade hidden under its tail | m3rq 1124 |
| gen 2 | m19qq 198 | m19qq 336 |
| linearize | 17 | 17 |

The trace kernels are the critical path; shading is almost fully hidden by PDL.

## Changes

Each change has its own switch, and the defaults are the kept setting. Most switches are compile-time `-DBARNEY_<TRACK>_*`; some
also have a `BN_*` runtime env override.

**host**
- Kernel-only frame: no host syncs between generations. The end-of-shade kernel writes the count and the next launch params
  (`BARNEY_KONLY`).

**shade**
- Lean triangle resolve fused into shade, so there is no m8 launch (`BARNEY_SHADE_FUSED`, `ResolveLean.h`).
- Staged shade loads and a gen-0 split.
- Camera rays are recomputed, not stored (CAMVIRT, `CameraRay.h`).
- Vector RED into the framebuffer.

**ray queue**
- 32-B hot ray records (origin, dir, tmax, flags; `BARNEY_RAY_SPLIT=2`); the rest stays in PathState.

**trav / pf**
- Lean stack, leaf tie, octant near/far (w4d).
- L1::32B prefetch of the stack top and the rest of the leaf (`BARNEY_PF2_*`).
- ALU diet: SATSEL / NOTMAX / TRI (w9a).

**w2c / w3b**
- Reversed block order and retuned collapse costs.
- Gen-0 longest-first launch order.
- `BARNEY_W3B_PERIOD 8`.

**w4a / p4a**
- 64-B quantized wide nodes with 8-bit child boxes (kernels m3q and m19qq).

**w4b / p4b**
- PDL: shade starts on finished trace chunks (`W4bPdl.h`).

**w5a**
- DFS-ordered SAH triangle BLAS: prims are renumbered in leaf DFS order.
- A root outlier split for the ground plane; 64 bins (`W5aSAH.h`).

**w5b**
- Any-hit shadow walk for gen >= 2 (m19 / m19qq, `W5bShadow.h`).

**w8**
- Soup records carry geomID and primID in v0.w and e1.w.
- So every leaf tie test must use `(A.w|B.w)&C.w`; this is exact because e2.w = 0.

**w9b**
- Coherent lane refill for gen 1 (m3r / m3rq, `W9bRefill.h`): 8 chunks of 32 rays per warp, refill when fewer than 24 lanes are alive,
  leaf batching LT = 8. Lanes per instruction go from 9.6 to about 16.

**w9d**
- 1D generic and user-geometry launches.
- L1 prefetch in m13 and in cuBQL's two-level walk (the patch above).

**w11c: gen-0 "ray-raster"** (removed from main, 2026-12-19; together with the raster parts of w13a below) (new; `BARNEY_W11C`, runtime `BN_W11C`, `W11cRaster.h`, `W11cWorld.h`)
- Triangles are binned to the screen, and each pixel's exact queue ray is tested against them. The closest hit is kept with a 64-bit
  atomicMin.
- It is the same hit as traversal up to ties. `BN_W11C=2` runs both and compares them.
- It is on only for single-instance triangle worlds with triangles <= F x rays, so it is off at 125M.
- Result: -9% at 4.2M.

**w11d: SHFAR + QFLAT** (new)
- Gen-1 shadow lanes sort children farthest-first (`BARNEY_W11D_SHFAR`).
- QFLAT quantizes flat children tighter (`BARNEY_W11D_QFLAT`, Group.cu).
- Result: -1.7% / -3.2%.
- QFIX (`BARNEY_W13C_QFIX`, w13c) fixes the case where QFLAT made a node about 1.65x coarser (a flat child at the node bottom).
  It never happened on blobs, so timing is neutral; it did happen on instances and spheres.

**w11a: OODRE** (new; `BARNEY_W11A_OODRE`)
- Recomputes o*rcp instead of keeping it live, which removes the m3rq spill.
- Result: -1.8% / -1.2%.

**w11b: CTL + SPEC** (new; `BARNEY_W11B_CTL`, `BARNEY_W11B_SPEC`)
- The next generation's launch is enqueued speculatively, before the count is known.
- Result: -1.3% / -0.8%.

**w12b: FFMA2 slab math + partial sort** (new; `BARNEY_W12B_F2=13`, `BARNEY_W12B_PSORT=1`)
- The quantized-node slab planes are paired into FFMA2/FMUL2: 12 instead of 24 FFMAs. This is bit-identical to scalar FFMA.
- The child sort drops compare-swap (1,3). Slot 0 stays exact. Misordered entries cost only visits, because pops cull by distance.
- Result: -2.4% / -2.6%.

**w13a: shorter gen-0 raster chain** (removed with w11c) (new; `BARNEY_W13A_*`, runtime `BN_W13A_*`, `W11cIsect.h`)
- The pair map is built in 256-pair windows, so less static shared memory is needed and more of L1 is left for the ray records
  (`WIN`).
- `k_resolve` is gone: the gen-0 shade loads the 64-bit key and resolves it itself (`FUSE`; `BN_W13A_FUSE=2` cross-checks it
  against `k_resolve`).
- Big triangles (the ground plane) go into a list of up to 32 entries that the shade tests per 4x8 block, instead of being cut into
  about 22K pieces (`BIGL`, `BIGILP`).
- The raster now runs up to 7 tris per ray (`MAXF`; it was 4).
- Result: -3.5% at 4.2M, -5.6% at 9.4M (768x384). 125M is unchanged, because the raster is off there.

**w10**
- Gen-1 shadow deferral; compiled in but off.

## Measured and refuted

| idea | result |
|---|---|
| uniform / two-level grid / hash acceleration | 1.5-2.7x slower than a binary BVH |
| speculative descend prefetch in m3 | neutral |
| 2 or 4 lanes per ray | +31..61% |
| packet traversal for gen-0 camera rays | slower |
| role-split shadow / bounce queues | slower |
| L2 persistence / carveout | no gain |
| treelet restructuring | no gain |
| TMA, persistent warps, bounce-ray sort, CW8 | no gain |
| fp16 box tests | slower |
| refill for gen 0 / gen 2 | slower |
| spatial splits, SAH cost retune | plateau |
| Baldwin-Weber leaf test | -5% at 4.2M, but changes images; not adopted |
| more or fewer registers / 2-warp blocks (w12c) | 56 regs +4.7/+10%, 48 regs +22/+35%, 72/80 regs worse; trace kernels are issue-bound, not latency-bound |
| light-space shadow raster for the directional light, an irregular z-buffer (w12a) | exact but +12%: the raster costs about 290 us to save about 117 us |
| node+triangle interleaved layouts / leaf copies at 125M (w12d) | +1.4..+17% |
| chunked gen-1 shade -> gen-2 m19qq chain inside the gen-1 tail (w13b) | -1.4% at 125M (below the keep rule), +1.6% at 4.2M |
| quantization-aware collapse, reinsertion optimization (w13c) | quantization costs only about 1.2% of visits; reinsertion -2% visits but at most -0.6% time, 4 s/iteration build |
| screen-space subtree entry lists for gen-0 camera rays at 125M (w13d) | up to 60% fewer inner visits, but +35% leaves; +2.5..+7% |

## Bottleneck

Gen-1 traversal is issue-bound:
- about 16 of 32 lanes per instruction;
- about 95 SASS instructions per visit, about 70 of them ALU-pipe: 24 PRMT dequant, about 20 sort, 12 min/max, 9 select, plus the push.

Our current SOL estimate is about 1.0-1.1 ms at 4.2M.
