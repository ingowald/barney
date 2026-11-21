# Trace-kernel optimization on GB200 (2026-11-17, branch opt/trace-sol, uncommitted)
<!-- Paths below refer to the original working tree; see README.md for the mapping into perf/. -->

blobs 4.2M tris, 1920x1080, 1 spp, `BARNEY_CONFIG=triSAH=on`, one GB200 GPU.
Harness: `iter.sh TAG` (build -> 50-frame time -> image check -> ncu), `deep.sh` (full ncu of
one launch), `regress.sh` (other scenes). Image check: vs the legacy cuda kernel (50 frames);
bit-exact changes show tens of px; non-bit-exact ones must stay within the noise floor
(OptiX vs legacy = worst 16x16 block 2.64/255, |mean signed| <= 0.05/255).

| it | change | frame ms (cuda) | kept |
|---|---|---|---|
| 0 | baseline (perf-p1) | 9.06 | |
| 1 | own triangles-only traversal: shared-mem stack, FMA slab test, prim lookup once | 7.50 | yes |
| 2 | m3 as 1D launch, 128-thread blocks (warp = 32 consecutive rays) | 7.03 | yes |
| 3 | resolve: call the triangle program inline | 6.92 | yes |
| 4 | triangles-only resolve kernel m8 (no function pointers): 254 -> 164 regs | 7.01 | yes |
| 5 | m8 capped at 2 blocks/SM (material code force-inlined in the trace TU only) | 6.70 | yes |
| 6/14 | m8 at 3 blocks/SM (77 regs) | 5.97 (vs 5.90) | no |
| 8/11 | m3 at 80 / 72 regs (fewer spills, lower occupancy) | 6.74 / 6.10 | no |
| 9 | 4-wide BVH (128 B SoA nodes, SAH-greedy collapse of the binary SAH tree) | 6.30 | yes |
| 10 | soup stores (v0,e1,e2); branchless Moller-Trumbore | 5.90 | yes (noise-level image change) |
| 12 | world ray in shared memory | 6.00 | no |
| 15/16 | persistent warps + ray refill (Aila-Laine), REFILL 8 / 32 | 7.97 / 7.89 | no (L1 locality lost) |
| 17 | BLAS leaf size 1/2/8 | no effect | no |
| 19 | wide-only m3 + binary fallback m7 (host picks per world) | 5.61 | yes |
| 21 | wide BVH collapse on the GPU (build +20 ms instead of +250 ms) | 5.60 | yes |
| 22 | sort bounce rays by (kind, octant, origin Morton) before traversal | 6.43 | no (queue already spatially coherent; sort cost) |
| 23 | SASS audit: spills are 1.4% of instructions; stalls are first use of node/triangle loads | - | - |
| - | m3 blocks 64x16 / 32x32 (64 regs), 64x20 (48 regs), shared stack depth 24 / 8 / 4 | 5.52 / 5.51 / 6.06 / 5.77 / 5.52 / 5.54 | 32x32, depth 16 |
| 24 | quantized 64 B wide nodes (8-bit child boxes) | 5.80 | no (less memory, more ALU, looser boxes) |
| 25 | resolve kernel m8 as a 1D launch (256-thread blocks) | 5.44 | yes |
| 27 | m8 resolves straight from the hit record (no TraceInterface object; ray pointer asserted global) | 5.34 | yes |
| 28 | m8 capped at 4 blocks/SM (64 regs) | 5.30 | yes |
| 29 | Ray hit fields written as 16-byte vectors | 5.30 | no (layout not 16-B aligned; stores were not the limit) |
| 30 | resolve data path: triangle from the soup (3 vector loads), per-geometry attribute mask to skip the scope dispatch, 16-B aligned instance records with vector transform loads | 5.33 | no (reverted) |

Resolve after it30 (ncu, gen 0): ~690 warp instructions per ray, issue active 8%, stalls
48% long-scoreboard / 38% LSU-queue throttle, ~34 local stores per ray. The local traffic is
barney's per-hit HitAttributes (~180 B, attribute arrays indexed dynamically) and PackedBSDF
built in local memory, plus DRAM round trips for triangle and Ray data. Removing it means
redesigning HitAttributes / the material interface (outside the trace kernels).

Per frame, trace kernels only (ncu): 7.41 -> 3.97 ms (traverse 5.85 -> 2.99, resolve 1.56 -> 0.99).
Frame: 9.06 -> 5.29 ms (-42%).

Validation (validate.txt): 13 scenes x 6 configs (default; no SAH; no wide BVH -> binary
kernel; no triangle soup; tcTrace; no shadow any-hit), 30 frames vs the legacy kernel:
all within the noise floor (alphamix flags equally for the pre-optimization build:
stochastic alpha). Multi-GPU (NVHPC container, 1/2/4 data-parallel ranks, blobs and
instances): images match the pre-optimization MPI build within noise; 4 ranks blobs
15.58 -> 11.70 ms, instances 14.15 -> 11.11 ms.
Other scenes (30 frames, pre -> opt): instances 7.29 -> 4.88; alpha, mixed, spheres, tubes,
volume, blobs+cut unchanged (other kernels), images within noise.
tcTrace=on is now slower than SIMT (6.00 vs 5.60): m6 (1.31 ms) loses to m3 on camera rays (0.84).

Where the kernels stand (not at a hardware limit; see the final ncu profile ../ncu/optimized.ncu-repz):
- m3: issue active 54-61%, SM 37-50%, L1 57-58%; 9-14 of 32 lanes active (incoherent rays),
  long-scoreboard stalls on node loads, spills at the 64-reg cap.
- m8: L2 35-48%, 21% occupancy (110 regs), latency-bound gather of hit data.


## Round 3: whole frame (2026-11-17)

ncu of all 11 kernels of a frame (sol/frameprof.sh). generateRays (496 us) and the resolve
kernel were LSU-queue bound on field-by-field struct copies.

| it | change | blobs ms/frame | kept |
|---|---|---|---|
| 32 | ray-queue I/O as 16-byte vectors (Ray 144 B, PathState padded 28 -> 32 B, HitIDs 16 B) in generateRays / shadeRays; warp-aggregated append in generateRays; resolve write-back of the hit tail [32,144) as 7 vectors | 5.28 -> 4.31 | yes |
| - | shadeRays register cap 4 / 6 / 8 blocks per SM | 4.26 / 4.33 / 4.41 | no (cost mixed+cut 1.2 ms) |
| - | value-initialized new rays; generateRays keeping stale slot bytes | 4.39 / 4.55 | no |

Per kernel (us, blobs): generateRays 496 -> 173; resolve 500/409/84 -> 168/190/50;
shadeRays 422/318/29 -> 360/306/27. Frame 4.30 ms (pre-optimization 9.04, -52%).

Validation (validate3.txt): 78/78 image checks pass. Speed vs pre-optimization: 12 of 13 scenes
faster (blobs -52%, instances -49%, zoo -11%, volume -10%); mixed+cut +3.1% and volmix+cut +0.9%.
mixed+cut: the cut-plane filter kernel m4 (unchanged code, identical SASS) executes 3.5% more
instructions on the same rays when generateRays writes rays with vector stores instead of
member-wise copies (order and values identical; keeping the slot's stale bytes recovers about
half). Root cause not determined; m4 itself (124 regs, 1.1 KB stack, generic TraceInterface path)
is the next optimization target for cut-plane scenes.

Final whole-frame profile with source: ../ncu/optimized_frame.ncu-repz.

## Round 4: cut-plane worlds (2026-11-17)

ncu of the filtering kernel m4 on mixed+cut: 124 regs, 13% occupancy, 2.75/32 lanes active on
bounces, 368M local sectors; cuBQL generic traversal + per-candidate rejection of hits on the
cut-away side (rejected hits cannot shrink tMax, so the cut-away half is fully traversed).

| it | change | mixed+cut / blobs+cut ms | kept |
|---|---|---|---|
| 33 | shadow early-exit in m4 when only the cut plane filters | 37.1 / 10.8 | yes (harmless; superseded) |
| 34 | cut-only worlds (opaque materials) leave m4: mode 9 = 4-wide triangles kernel + inline plane test, mode 12 = user-geometry kernel + inline plane test | 30.6 / 3.67 | yes |
| 35 | clip every ray to the visible half-space before traversal in modes 4/9/12 (as generateRays does for camera rays) | 7.79 / 3.17 | yes |

Validation (validate4.txt): 78/78 image checks pass; vs pre-optimization blobs -52%, instances
-48%, blobs+cut -72%, mixed+cut -78%, zoo/volume -9%, volmix+cut +1.6% (volume kernel, unclipped,
within run-to-run variation). Multi-GPU (1/2/4 ranks, blobs, instances, mixed+cut): images match
the pre-optimization MPI build; mixed+cut 4 ranks 49.0 -> 12.7 ms.
Still on m4: coverage (alpha) worlds -- alpha 25.5 ms, alphamix 13.7 ms.

## Round 5: stochastic-coverage worlds (2026-11-17)

ncu of m4 on alpha: traversal (cuBQL generic, local stacks) ~45% of stalls, triangle filter
(full hit attributes per candidate) ~10-15%, 124 regs.

| it | change | alpha / alphamix ms | kept |
|---|---|---|---|
| 36 | mode 13: triangles-only coverage worlds use the 4-wide lean traversal, calling the unchanged triangle filter per candidate | 21.9 / 14.0 | yes |
| 37 | constant-coverage fast path in the triangle filter (matte/PBR with constant color+opacity): same RNG updates and coin flip, no hit attributes | 13.3 / 12.9 | yes |
| 38 | cut plane passed as a traceRayT argument instead of a TraceInterface member (the generic kernels keep that object in local memory) | mixed 11.11 -> 10.95 | yes |
| 39 | fast filter only in modes 4/13 (m5 volume kernel keeps the plain filter: its regs/stack had changed and volmix lost 0.8 ms) | volmix 22.0 -> 21.2 | yes |

Image check for stochastic coverage uses the independent-noise floor (OptiX vs legacy on alpha:
worst 16x16 block 4.83/255, 64x64 1.00); mode 13 vs legacy 4.81 / 1.02.
Validation (validate6.txt): 78/78 pass; vs pre-optimization: blobs -52%, instances -48%,
alpha -49%, alphamix -10%, mixed -4%, spheres -5%, tubes -3%, zoo -9%, volume -10%, volmix -1%,
blobs+cut -72%, mixed+cut -79%, volmix+cut +1.4%. Multi-GPU images (blobs, instances, mixed+cut,
alpha at 1/2/4 ranks) match the pre-optimization MPI build.

## Round 6: volumes and cuBQL-side tuning (2026-11-17)

ncu of the volume kernel m5 on volmix: ~45% of stalls in cuBQL's generic walk of the *triangle*
BLAS (not the volume code, ~3%); 205 regs, 8.5% occupancy.

| it | change | result | kept |
|---|---|---|---|
| 40 | full replacement of cuBQL's two-level walk in m1/m4/m5/m12 (shared or local stack, 4-wide triangle BLASes) | volmix -14%, but spheres +17%, alphamix +43% (binary user-geometry walk slower than cuBQL's) | no |
| 41 | hybrid: cuBQL walk, but enterBlas runs the 4-wide walk for triangle BLASes and hands cuBQL an empty BLAS; m5 only (in the 80-reg m1/m12 the extra code alone cost 10-25%) | volmix 21.2 -> 17.9, volmix+cut 18.0 -> 15.4, volume +7% | yes |
| - | user-geometry leaf size 2/4/8/16 (shallower tree) | spheres 9.2 -> 10.2/12.0/14.8/19.4: slower (every prim is a dispatched intersection) | no |
| 42 | SAH for user-geometry BLASes (with triSAH), leaf 1 | -2..2.5% on user-geometry scenes, ~+30 ms build | yes |
| 43 | triangle makeLeafThreshold 2 (earlier sweep only changed the cap, a no-op) | blobs -3%, instances -5%, blobs+cut -8%, build -10 ms | yes |
| - | register caps for m1/m12 (2/4 blocks) and m4 (2 blocks); m4 3 / m5 2 do not build | no gain (current caps already best) | no |
| 44 | Morton launch order of generateRays tiles (block -> tile slot permutation, pixel IDs unchanged) | -0.8..-3.3% on every scene | yes |

Validation (validate7.txt): 78/78 pass; every scene faster than pre-optimization: blobs -54%,
instances -51%, alpha -56%, alphamix -13%, mixed -7%, spheres -8%, tubes -3%, zoo -10%,
volume -2%, volmix -17%, blobs+cut -75%, mixed+cut -80%, volmix+cut -17%.
Multi-GPU (val7.txt, 1/2/4 ranks): images match; 4 ranks blobs 14.8 -> 10.3, instances 13.5 -> 9.7,
mixed+cut 49.3 -> 12.4, alpha 24.9 -> 14.3 ms.

## Round 7: user geometry (2026-11-18)

nsys + ncu of blobs / spheres / tubes. tubes: user-geometry resolve m2 4.35 ms/frame at 254 regs,
47-55% `no_instructions` (function-pointer resolve across program sets); traversal m1 13.8 ms,
~40% of stalls in cuBQL's binary walk with 1.8G local L2 sectors.

| it | change | result | kept |
|---|---|---|---|
| 45 | m15: user-geometry resolve without function pointers (switch over inlined Spheres/Cylinders/Cones/Capsules resolve programs; sphere programs moved to SpheresPrograms.h); needs -Xptxas --disable-optimizer-constants (constant bank overflow at device link), set in barney CMake for the cuda backend | tubes 18.9 -> 17.0, zoo 23.6 -> 19.9, spheres/mixed -2..-3% | yes |
| - | m15 register caps (2/3 blocks) | do not build (callee regs) | no |
| 46 | 4-wide BVH for user-geometry BLASes, walked by the enterBlas hook in m1/m12 (and m5 for triangles); cap kept at 3 blocks (2 is slower); no wide BVH for volume groups (macro-cell walk is slower through it) | spheres 8.66 -> 5.70, mixed 10.3 -> 6.9, tubes 17.0 -> 12.7, zoo 19.9 -> 14.7, mixed+cut 7.1 -> 4.7 | yes |

Validation (validate8.txt): 78/78 pass; vs pre-optimization: blobs -54%, instances -51%, alpha -57%,
alphamix -13%, mixed -40%, spheres -41%, tubes -35%, zoo -44%, volume -2%, volmix -17%,
blobs+cut -75%, mixed+cut -87%, volmix+cut -17%. Non-default triWide=off: mixed/spheres ~10% slower
than pre-optimization (hook code costs spills in m1 even when unused).
Multi-GPU (val8.txt): images match at 1/2/4 ranks for blobs, instances, mixed+cut, alpha, zoo;
4 ranks: mixed+cut 49.3 -> 9.9, zoo 25.5 -> 18.9, blobs 14.8 -> 10.4 ms.
Remaining per-frame (spheres): m1 traversal 3.9 ms, shadeRays 0.65, m15 0.80, generateRays 0.18.

## Round 8: traceRays_m3 divergence / occupancy / coalescing (2026-11-18)

| change | blobs / instances / alpha / blobs+cut ms | kept |
|---|---|---|
| group shadow and bounce rays into per-warp runs in shadeRays (warp-aggregated appends) | no change on any scene (+-0.3%) | no |
| leaf postponing (Aila-Laine speculative traversal: park a leaf, keep walking inner nodes, test leaves together) | 4.17 / 3.75 / 12.69 / 2.93 vs 4.16 / 3.60 / 11.31 / 2.84: slower | no |
| ray origin/direction/tMax read as two 16-byte loads at trace start | -0.2..-1.1% on all scenes | yes (uncommitted) |

m3 limits: occupancy capped at 50% theoretical by 64 regs (lower caps spill and are slower),
achieved 36-43%; DRAM 5-8% (latency-bound, not bandwidth); node/triangle accesses are per-ray
random by construction; 8-14 of 32 lanes active on bounce rays.

## Round 9: compressed 8-wide BVH (CWBVH-style) for the triangle kernels (2026-11-18)

80-byte nodes: float3 origin + per-axis power-of-two exponent, 8-bit quantized child boxes
(outward, verified), inner-child mask + contiguous inner children, per-node contiguous leaf
triangles (separate v0/e1/e2 array in CW8 order + map to BVH-order prims), octant child slots;
GPU level-wise build. Traversal in m3/m9/m13. Images identical to the 4-wide path.

| variant | blobs / instances / alpha / blobs+cut ms |
|---|---|
| 4-wide (current, baseline) | 4.16 / 3.59 / 11.26 / 2.79 |
| CW8 v1: I2F decode, triangles of hit leaves tested at node visit | 4.78 / 4.18 / 13.34 / 3.29 |
| v2: byte_perm byte->float (no I2F), near/far plane swizzle per ray | 4.67 / 4.12 / 12.66 / 3.19 |
| v3: one near-to-far key list for inner and leaf children | 4.66 / 4.02 / 12.59 / 3.41 |
| v4: + group distance (min child tin) culled at pop | 4.74 / 4.09 / 12.77 / 3.47 |

ncu (m3, first bounce, v1): long_scoreboard 38% -> 25% and issue active 58% -> 66%: latency is
hidden, but the kernel becomes instruction bound (8-child decode + tests), occupancy is still
register-capped at 50%, and octant order / group-level culling visit more nodes than the 4-wide
per-child sorted, distance-culled stack. Reverted; the patch is in sol/cw8_experiment.patch.

## Round 10: speed-of-light model for triangle traversal (m3) (2026-11-18)

Inputs: per-ray step counts from a stats build (`-DBARNEY_TRAV_STATS=1`, dumps per-ray
inner/leaf/triangle counts with `BN_TRAV_DUMP=prefix`; `solmodel/rays/*.bin`), SASS-level ncu of
gen-1 m3 (`solmodel/`), L1 micro-benchmark (`solmodel/l1bench/`). Model scripts:
`solmodel/raysim.py`, `solmodel/designsim.py`, `solmodel/sweep.py`.

Per ray (blobs): gen 0 12.2 inner / 1.5 leaves / 2.8 tris; gen 1 15.1 / 2.1 / 3.9; gen 2 15.7 / 2.5 / 4.6.
Gen-1 m3: 993M warp instructions = 3,008 thread instructions per ray at 8.6 of 32 lanes.

| region (gen-1 m3) | warp inst | lanes | thread inst / ray |
|---|---|---|---|
| inner box test + sort | 41% | 12.9 | 1,823 (121 / visit) |
| leaf + triangle tests | 29% | 3.4 | 350 |
| stack push (3 divergent branches, smem address rematerialized per push) | 13% | 6.8 | 308 |
| pop loop | 13% | 4.5 | 206 |
| outside the loop | 3% | 29.5 | 269 |

- Warps run max(steps) of their 32 rays: 39.8 loop iterations per warp vs 17.2 steps per ray (2.32x);
  group of 8 rays 1.68x, 4 rays 1.41x. The lock-step model reproduces the measured loop count
  (3.554M vs 3.541M) and the instruction total (1,019M vs 993M).
- Floors of gen-1 m3 (1.41 ms): L1 data-pipe wavefronts 52% of peak (0.73 ms), issue 63%, L2 8%, DRAM 6%.
  Stalls: long scoreboard 4.0 cycles per issue (first use of node data); about 3,000 cycles per warp iteration.
- Modelled warp instructions vs today: lean step code 1.7x; + warp-batched triangle tests 2.1x;
  + per-warp coherent ray chunks with lane refill: 64 rays 2.6-2.8x, 128 rays 3.0-3.4x, 256 rays 3.1-3.8x
  (bounce generations; camera rays gain 2.1-2.2x, nearly all from lean code + batched triangles).
- L1 micro-benchmark (GB200): a warp's 16-B loads from different 128-B lines at the same offset cost one
  data-pipe wavefront per lane (bank conflict); rotating the chunks per node cuts that 2.8x;
  256-bit loads (`ld.global.nc.v8.f32` = LDG.E.ENL2.256) alone 1.5x; 8 lanes sharing a line 4 wavefronts.

| experiment | blobs / instances ms | kept |
|---|---|---|
| bank-swizzled 4-wide nodes (32-B chunk c at slot c ^ (node & 3), four 256-bit loads; `BARNEY_WIDE_SWZ`) | 4.28 / 3.72 vs 4.15 / 3.59: slower | no (flag, default off) |

Swizzle: m3 data-pipe wavefronts fell only 13% (lanes share upper-tree nodes), instructions +3%, long
scoreboard 3.97 -> 4.30. Today's m3 is latency-bound (iterations x round trip), not L1-throughput-bound;
the swizzle becomes relevant once refill raises the work per unit time to the L1 floor.

## Round 11: building the SOL design (2026-11-18)

| change | blobs / instances ms (30 frames; base 4.16 / 3.60) | kept |
|---|---|---|
| lean m3 step: one 8-byte stack entry (node, dist) and a per-thread stack column, branch-free push (sorted hits are a prefix: entry k at sp+np-k), empty child slots = all-+inf boxes (always miss with finite tmax: no EMPTY compare), MT with `rcp.approx`, predicated hit update | 3.90 / 3.34 | yes |
| m3/m7 take the kernel's literal mode for the cut clip (t0 folds to 0); bestInst set by the caller when tmax shrank (not live in the loop): node-pointer spill gone, local loads 27M -> 8M sectors | 3.81 / 3.36 | yes |
| register cap 72 (`BARNEY_TRAVERSE_MIN_BLOCKS_TRI=28`) | 3.78 / 3.34; does not stack with the swizzle | no |
| lane refill: warp = block walks CHUNK queue rays, idle lanes (>= K) take the next ones (`refill_experiment/`) | chunk 128: 4.12 / 3.96; 64: 3.98 / 3.68; K=16 4.15; + 256-bit swizzle 4.02; + 16-B swizzle, chunk 64: 3.92 / 3.69 | no |
| factoring the step into a function (for refill): ptxas spills the node pointer again (+2.5%) | 3.91 / 3.45 | no (one loop body) |
| 16-byte bank swizzle (`BARNEY_WIDE_SWZ=2`: chunk c of node i at slot c ^ (i & 7), 128-bit loads) | 3.77 / 3.36; mixed / spheres / tubes / zoo -1..-2% | yes |
| lean generic wide walk (`wideForEachPrim`, the wide hook of m1/m5/m12): 8-byte local stack entries, branch-free push | mixed 6.71 -> 6.58, spheres 5.57 -> 5.44, tubes 12.50 -> 12.23, zoo 14.43 -> 14.16 | yes |

Refill: SIMT 9.2 -> 12.0 lanes and warp instructions -11% on gen-1 m3, as modelled, but the L1 data pipe
became the limit (218M -> 268M wavefronts, 64% of peak: record writes and ray fetches of finished rays are
scattered, node loads run 20 lanes deep into bank conflicts) and L2 traffic rose 20% (lanes span a wider
window). Warp-batched triangle tests were not built: without speculative continuation a batch handles
only the leaves of one iteration (about 7 triangles, one pass, as today), with continuation it is the leaf
postponing of round 8 (slower).

Gen-1 m3 (blobs): 1.413 -> 1.265 ms; warp instructions 999M -> 839M; SIMT 8.6 -> 9.2.
Validation (validate_r11.txt, `valcheck.py`): 78/78 pass; vs round 9: blobs -9.2%, instances -5.9%,
alpha -8.9%, mixed -4.2%, spheres -4.6%, tubes -3.8%, zoo -3.2%, mixed+cut -1.5%, volmix -0.7%,
blobs+cut -0.7%, volume +0.4% (noise), alphamix -0.1%.

## Round 12: SAH-optimal 4-wide collapse (2026-11-18)

The greedy collapse (open the largest-area child until 4 slots) left many wide nodes with 2-3
children: blobs 1.154M wide nodes over 2.30M leaves. New: dynamic program after Ylitie et al. 2017
(per binary node the cheapest cover of its subtree with 1..4 slots: wide node, leaf of the subtree's
contiguous prims up to 15, or split further), bottom-up on the GPU (second child to arrive computes
the parent), then the level-by-level emitter takes the DP decisions. Config `wideSAH` (default on).
Collapse time 1.4 -> 2.3 ms per BLAS. Costs relative to a wide-node visit: triangles cLeaf 0.2,
cPrim 0.8; user geometry cPrim 4.

| triangle cost sweep (host prototype, then GPU) | blobs ms | wide nodes | prims/leaf | instances ms |
|---|---|---|---|---|
| greedy | 3.78 | 1,154,244 | 1.81 | 3.37 |
| cPrim 0.3 | 3.69 | 570,220 | 2.52 | 3.28 |
| cPrim 0.4 | 3.64 | 631,559 | 2.29 | 3.27 |
| cPrim 0.6 | 3.59 | 755,534 | 2.03 | 3.24 |
| cPrim 0.8 (default) | 3.59 | 823,650 | 1.93 | 3.22 |
| cPrim 2.0 | 3.60 | 895,791 | 1.83 | 3.23 |

The gain is from fuller nodes, not bigger leaves: at cPrim 2 almost nothing is merged and the gain is
the same. User geometry (cPrim 1 / 2 / 4 / 8 vs greedy): spheres 5.49 / 5.41 / 5.41 / 5.41 vs 5.44,
tubes 12.36 / 12.13 / 12.11 / 12.11 vs 12.23, zoo 14.33 / 14.03 / 14.05 / 14.05 vs 14.14.

Validation (validate_r12.txt): 78/78 pass, no configuration slower than round 11 by more than 0.8%.
Default config vs round 11: blobs -4.7%, instances -4.4%, blobs+cut -5.0%, alpha -1.8%, zoo -1.1%,
tubes -0.9%, mixed / spheres -0.7%, volmix / volmix+cut -0.6 / -1.1%, alphamix +0.1%.
Rounds 11 + 12 vs round 9 (commit 983f7a8): blobs 4.15 -> 3.59 ms (-13.4%), instances 3.59 -> 3.23 (-10.1%),
alpha 11.29 -> 10.10 (-10.5%), blobs+cut -5.7%, spheres -5.2%, mixed -4.9%, tubes -4.7%, zoo -4.2%.

## Scaling study (2026-11-18, `scale.sh`, scale.g*.txt): blobs grid x tessellation, ms/frame

| triangles (grid, tess.) | resolution | round 9 | round 11 | round 12 | r12 vs r9 |
|---|---|---|---|---|---|
| 4.2M (4x4, 512x256) | 1080p | 4.16 | 3.76 | 3.59 | -13.9% |
| 16.7M (8x8, 512x256) | 1080p | 4.51 | 4.10 | 3.91 | -13.3% |
| 67M (8x8, 1024x512) | 1080p | 5.47 | 4.94 | 4.54 | -17.0% |
| 268M (16x16, 1024x512) | 1080p | 7.59 | 7.08 | 7.08 | -6.8% (binary fallback) |
| 268M | 4K | 23.07 | 21.26 | 21.27 | -7.8% (binary fallback) |

- The SAH collapse matters more as data grows: -4.6% at 4.2M/16.7M, -8.1% at 67M.
- 268M: no wide BVH at all (r11/r12 images identical to r9): the leaf ref keeps the prim offset in 27 bits,
  so a BLAS over 134M prims fails the encoding and the world falls back to the binary kernel (m7).
- Gen-1 traversal 4.2M -> 67M (`ncu/r12_frame_67M.ncu-repz`): 1.16 -> 1.70 ms; L2 hit 64 -> 52%, DRAM read
  0.63 -> 1.59 GB, DRAM throughput 7.6 -> 12.9%, long-scoreboard stall 4.2 -> 6.2 cycles per issue:
  more DRAM latency, still nowhere near DRAM bandwidth.

## Frame time vs triangles, all builds (2026-11-18, `weak.sh`, weak.g*.txt; deck slides 13-14)

4x4 blobs, tessellation 256x128 .. 4096x2048, 1080p, 1 spp, 20 frames, one GB200 (ms/frame):

| triangles | current (r12) | round 9 | split pre-opt (perf-p1) | upstream OptiX | upstream CUDA |
|---|---|---|---|---|---|
| 1.0M | 3.12 | 3.57 | 7.72 | 14.51 | 26.88 |
| 4.2M | 3.58 | 4.19 | 9.01 | 15.43 | 30.64 |
| 16.7M | 4.35 | 5.25 | 10.84 | 17.15 | 35.10 |
| 67M | 5.21 | 6.38 | 13.77 | 18.80 | 40.50 |
| 125M | 5.82 | 7.51 | 15.07 | 19.80 | 42.39 |
| 268M | 9.90 (binary fallback) | 10.42 (fallback) | 15.87 | 20.63 | 44.62 |

## Multi-GPU weak scaling, ring vs all-to-all (2026-11-18, job 189471; tcrt/multinode/ctr_weak.sh, weak*.txt)

31M triangles per GPU (data-parallel slices of one mesh), one GB200 node, NVHPC container, HPC-X
Open MPI (ob1, smcuda/tcp), 1080p, 1 spp, 20 frames. ms/frame at 1 / 2 / 4 GPUs:
ours all-to-all 4.76 / 14.57 / 11.89; ours ring 4.72 / 16.29 / 14.50; upstream OptiX all-to-all
17.77 / 26.20 / 21.32; upstream OptiX ring 17.75 / 26.53 / 23.61. Multi-GPU adds a near-constant
7-10 ms for both renderers; 2 GPUs slower than 4 everywhere (not explained yet). OptiX in the
container needs NVIDIA_DRIVER_CAPABILITIES=all (else optixInit fails, 7804).

### Where the multi-GPU overhead goes (nsys per rank, tcrt/multinode/nsys/, open with nsys >= 2026.3.2.476)

Frame on 2 GPUs, all-to-all, rank 0 (17.7 ms): ray generations incl. exchanges 0-7.2 ms (each
MPI_Waitall 0.1-0.4 ms; ray/hit payload goes peer-to-peer over NVLink, ~0.5 ms/frame); then one
MPI_Isend of 10.3 ms: rank 0 sending its own framebuffer tiles to itself (remoteRank 0, tag 0x123,
6.27 MB) in DistFB's owner gather. Open MPI's loopback path copies the GPU buffer in 16-KB
cudaMemcpy chunks (~0.6 GB/s; the ~390 small H2D/D2H copies per frame). Size is image/N, so the
4-GPU send is 3.1 MB / 5.2 ms: this is why 2 GPUs were slower than 4. Fix: local copy of the
owner's own tiles in DistFB (all channels) instead of MPI to self. pml ucx does not start in the
container (PMIx errors). Expected frame without it: ~7.4 ms on 2 GPUs, ~7.5 ms on 4 GPUs.

### Fix: the owner's own GPUs skip MPI in DistFB's per-frame gathers (color/normal, depth/IDs, motion)

Device-to-device copy (rtc copy, cudaMemcpyDefault) into the owner's gather buffers; MPI requests
start as MPI_REQUEST_NULL. Weak scaling, 31M triangles/GPU (tcrt/multinode/weak_fix.txt), ms/frame
1 / 2 / 4 GPUs: all-to-all 4.75 / 7.18 / 7.42 (was 4.76 / 14.57 / 11.89; 64% efficiency at 4),
ring 4.76 / 7.05 / 9.44 (was 4.72 / 16.29 / 14.50). Images bit-identical to before at 2 and 4
GPUs; depth buffer bit-identical to the 1-GPU run at 2 and 4 GPUs (TCRT_IDS).
Pre-existing, not from this change: all-to-all with ID channels at 4 ranks hits an illegal address
(upstream too); the ring works.

### NCCL host-API exchange for all-to-all (BARNEY_CONFIG=all2all:nccl, CMake BARNEY_NCCL, NCCL 2.26.5 from the NVHPC container in deps/nccl)

Grouped ncclSend/ncclRecv on the device stream for rays and hits (P2P/CUMEM over NVLink, 32
channels). Images bit-identical to MPI all-to-all. Slower: 2 / 4 GPUs 8.37 / 8.20 ms vs MPI
7.18 / 7.39. nsys (2 GPUs): the gen-1 hit exchange is one 1.22 ms ncclDevKernel_SendRecv vs a 0.22 ms
CUDA-IPC cudaMemcpy under MPI; NCCL_MIN/MAX_P2P_NCHANNELS=32 / NCCL_NCHANNELS_PER_PEER: no change;
NCCL_P2P_USE_CUDA_MEMCPY=1 hangs. After the DistFB fix MPI already moves rays/hits GPU-to-GPU over
NVLink with copy engines.
What the remaining 2.6 ms (rank 0, 2 GPUs) is: ~1.9 ms pack/unpack kernels (createRayOnly,
buildStagedRayQueue, buildHitsOnly 0.35-0.48 ms each, reduceReceivedHits), ~0.7 ms exchange.
Also: load imbalance - rank 0's slice traces in 1.21 / 1.51 ms per generation, rank 1's in
0.70 / 0.90 ms (contiguous triangle slices are not equal cost); rank 1 idles at every exchange.

### All-to-all pack/unpack kernels vectorized; balanced data split (2026-11-19)

Vector kernels: ms/frame at 1 / 2 / 4 ranks, all-to-all MPI 4.73 / 6.12 / 6.49 (was 4.75 / 7.13 /
7.38), NCCL 4.73 / 6.64 / 6.58; images bit-identical.
Data split (barney_bench TCRT_SPLIT=interleave:<chunk>, whole blobs round-robin over ranks instead
of one contiguous slice): 2 / 4 ranks 6.11 / 6.46 -> 5.76 / 6.12 ms (77% weak-scaling efficiency at
4 ranks); images within noise (0.04/255 worst block).
Progression at 4 ranks (all-to-all): 11.89 (start) -> 7.42 (DistFB self-copy) -> 6.49 (vector
kernels) -> 6.12 (interleaved split); 1 rank 4.73.

### Device-initiated exchange: BARNEY_CONFIG=all2all:direct (2026-11-19, uncommitted)

CUDA IPC maps every peer's ray and hit receive buffers (handles re-exchanged on collective resize);
k_pushRaysDirect packs 32-B RayOnly records in shared memory and streams them coalesced into each
peer's buffer, k_pushHitsDirect streams 112-B HitOnly records into the owners' buffers; one
stream sync + MPI_Barrier after each push, no data through MPI; the receiver still stages rays
locally. Versions (2 / 4 ranks, contiguous split, MPI all-to-all 6.10 / 6.51):
1. per-thread 16-B remote stores into the staged queues: 7.97 / 12.06 (uncoalesced NVLink writes)
2. coalesced block streams of whole 144-B rays: 6.14 / 7.28 (4.5x the ray bytes)
3. coalesced 32-B RayOnly + local staging: 5.94 / 6.24
With the interleaved split: 2 / 4 ranks 5.59 / 5.92 (MPI 5.76 / 6.10); 1 rank 4.73 -> 80% weak-
scaling efficiency at 4 ranks. Images bit-identical to MPI all-to-all.
Next: hits are 112 B x every rank x every ray; sending tHit first and the full hit only from the
winning rank would cut hit traffic ~N-fold (and could skip resolve on losing ranks).

### Two-step hit return in all2all:direct (2026-11-19, uncommitted)

Staged queues hold the same rays in the same order on every rank, so: (1) each rank writes the hit
distance of every staged ray into every peer's table (4 B); barrier; (2) the rank with the closest
hit (lowest rank on ties, as reduceReceivedHits) writes the 112-B hit into the owner's buffer, one
slot per ray; the owner reduces from its table. 2 / 4 ranks: 5.94 / 6.24 -> 5.64 / 5.80 ms
(contiguous split), 5.59 / 5.92 -> 5.33 / 5.39 ms (interleaved split; 1 rank 4.73: 89% / 88%
weak-scaling efficiency). Images bit-identical to MPI all-to-all (1 px at 2 ranks, < 8/255).

### all2all:lsa - direct mode on NCCL 2.32 symmetric windows; DistFB over NCCL (2026-11-19, uncommitted)

NCCL 2.32.6 (from cuplasma-perf3d/third_party, copied to deps/nccl-2.32). recv rays / hits / distance
table in one ncclMemAlloc'd window registered with NCCL_WIN_COLL_SYMMETRIC; peer pointers from
ncclGetPeerDevicePointer; LSA team must cover all ranks. Same kernels as all2all:direct.
DistFB gathers (color/normal, aux, motion, tile descriptors) through one helper: owner GPUs copy
locally, other ranks use ncclSend/ncclRecv when the context has an NCCL communicator, else MPI.
With all2all:lsa no device buffer goes through MPI: native runs with the host (non-CUDA-aware)
Open MPI + UCX work.
One node, container, 2 / 4 ranks: lsa 5.76 / 5.83 ms = direct (IPC) 5.73 / 5.84; images
bit-identical; MPI all2all unchanged (gather over MPI). Native (srun --mpi=pmix, system Open MPI
4.1.6, pml ucx), 1 node 4 ranks, 125M: 5.44 ms, image bit-identical to the container run.
Two nodes (rack 123, gb-nvl-123-compute[17-18]), native: barney + benchmark built against the system
Open MPI 4.1.6 (install-gb/opt_mpi_sys, tcrt/barney_bench_mpi_sys; the /cm openmpi4 4.1.8 build hangs
in the first cross-node MPI_Comm_dup), srun --mpi=pmix, pml ucx; tcrt/multinode/native_run.sh.
Weak scaling, 31M triangles per GPU, all2all:lsa, ms/frame (contiguous / interleaved split):
1 GPU 4.76; 2 GPUs 5.48 / 5.13; 4 GPUs 5.43 / 5.03; 8 GPUs on 2 nodes 5.59 / 5.49 (87% efficiency).
8-GPU 2-node image vs 4-GPU 1-node render of the same 251M scene: 24 px differ, all < 8/255.

## Latency experiments on the node-load stall (2026-11-19; tcrt/sol/pfab.txt)

The hot stall is the first FFMA after the 7 node loads (long scoreboard: it absorbs the node's L1/L2/
DRAM round trip). One GPU, blobs 4x4, ms/frame at 4.2M / 67M / 125M triangles:
| variant | 4.2M | 67M | 125M |
|---|---|---|---|
| baseline (SAH collapse) | 3.588 | 5.187 | 5.827 |
| prefetch.global.L2 of pushed children, 1 sector | 3.651 | 5.195 | 5.789 |
| same, 4 sectors (whole node) | 3.709 | 5.285 | 5.885 |
| prefetch.global.L1, 1 sector | 3.648 | 5.195 | 5.828 |
| L2 prefetch of the nearest pushed child only, 1 / 4 sectors | 3.615 / 3.658 | 5.194 / 5.232 | 5.844 / 5.871 |
| greedy collapse (wideSAH=off) | 3.769 | 5.770 | 6.550 |
| quantized 64-B nodes (greedy collapse, BARNEY_WIDE_QUANT=1) | 4.049 | 6.100 | 6.893 |
Prefetch, ncu gen-1 m3 at 125M (L2, 1 sector): long-scoreboard 6.32 -> 5.59 per issue, L2 hit 50.6 ->
56.5%, but instructions +7% and L2 sectors +27% (prefetches of entries culled before the pop): 2.30 ->
2.26 ms for that launch, nothing per frame. Quantized nodes stay 5-7% slower than full-precision
nodes with the same (greedy) collapse even at 125M. Neither kept (BARNEY_WIDE_PREFETCH default 0).
Fixed on the way: BARNEY_WIDE_QUANT builds did not compile (generic wide walk); the generic kernels
now keep cuBQL's binary BLAS in quantized builds (that walk never decoded quantized nodes).
The SAH collapse is worth more with size: 5% at 4.2M, 10% at 67M, 11% at 125M.

## Round 13: async node staging and occupancy (2026-11-20)

Question: can m3's long-scoreboard stall (node load on the critical path) be hidden with
cp.async pipelines into shared memory, or with more warps via shared-memory register spilling?
Blobs, one GB200, ms/frame (20 frames), 4.2M / 125M triangles. All images identical to m3.

| variant | 4.2M | 125M |
|---|---|---|
| m3 (64 regs, 32 warps/SM max: 32-thread blocks) | 3.60 | 5.82 |
| async K=2 v1: 2 rays/thread, BLAS + TLAS items by cp.async into smem (`AsyncTri.h`) | 5.58 | 7.95 |
| async K=2 v2: TLAS inline (sync), world ray cached in smem | 5.18 | 7.30 |
| async K=3 v2 | 6.35 | 8.76 |
| BLOCK 64, whole-program trace kernels | 3.62 | 5.85 |
| 48 regs, smem spilling (`enable_smem_spilling`), 40 warps | 3.82 | 6.33 |
| 40 regs, smem spilling, 48 warps | 4.09 | 6.65 |
| 40 regs, local spilling | 4.13 | 6.70 |
| smem stack depth 12 / 8 / 4 (rest local) | 3.60 / 3.65 / 3.73 | 5.87 / 6.00 / 6.08 |

ncu, gen-1 traversal at 4.2M (`async_k2_gen1.ncu-repz`, `var_b64m24sp_gen1.ncu-repz`):

| | m3 | async K=2 v1 | 40 regs + smem spill |
|---|---|---|---|
| time | 1.15 ms | 2.42 ms | 1.58 ms |
| warps resident / SM | 27 | 16 | 41 |
| issue active | 65% | 45% | 64% |
| long scoreboard / issue | 4.2 | 2.9 | 9.3 |
| L1 hit rate | 60% | 50% | 27% |
| instructions | 867M | 1258M | 1046M |

- Async staging does overlap the node loads (long scoreboard 4.2 -> 2.9), but costs +45%
  instructions (LDGSTS + LDS per chunk, +240M of divergent slot control flow) and per-ray
  state (89-105 regs + 13-18 KB smem per warp) cuts residency to 12-16 warps (24-33 rays/SM vs 27).
- More warps do not raise the issue rate: at 41 warps the L1 hit rate falls from 60% to 27%
  and each load waits longer (long scoreboard 9.3). The smem stack, staging buffers and spill
  space all come out of the same 256 KB as L1, which caches the hot upper tree levels.
- Conclusion: m3 is bound by node-load latency x L1 capacity for the working set of rays in
  flight. Latency hiding by more rays per SM thrashes L1; the remaining levers reduce the
  working set (fewer/smaller node fetches per ray, more coherent rays per SM) or the instruction
  count per ray (SIMT efficiency, 9-13 of 32 lanes).
- Code kept behind switches, all off by default: `-DBARNEY_TRI_ASYNC_KERNELS=1` + env
  `BARNEY_TRI_ASYNC=2|3`; `-DBARNEY_TRI_SMEM_SPILL=1` (needs CMake `-DBARNEY_TRACE_WHOLE_PROGRAM=ON`:
  ptxas allows the spill pragma only without -rdc, so traceRays.dev.cu gets its own object library).

### Round 13b: cuda::memcpy_async + cuda::barrier (bulk copies) (2026-11-20)

`-DBARNEY_TRI_ASYNC_BULK=1` (with `-DBARNEY_TRI_ASYNC_KERNELS=1`): each slot's item is one
`cuda::memcpy_async(dst, src, cuda::aligned_size_t<16>(128 | 96 | 48), bar)` into a per-thread
contiguous 144-byte buffer, with a per-thread, per-slot `cuda::barrier<thread_scope_block>`
(arrive / wait tokens). libcu++ lowers it to `cp.async.bulk` + mbarrier expect_tx (SASS UBLKCP.S.G,
SYNCS.*). Images identical; ms/frame 4.2M / 125M:

| | K=2 | K=3 |
|---|---|---|
| 16-byte cp.async (round 13 v2) | 5.18 / 7.30 | 6.35 / 8.75 |
| bulk (memcpy_async + barrier) | 9.92 / 12.81 | 11.75 / 15.13 |
| m3 | 3.60 / 5.85 | |

ncu gen-1 at 4.2M (`async_bulk_k2_gen1.ncu-repz`): 5.02 ms, issue active 27%, 1625M instructions,
of which 194M R2UR.BROADCAST. UBLKCP takes its addresses from uniform registers (one copy per warp
instruction), so 32 per-lane copies with different addresses compile to a loop over the lanes. Bulk
copies fit one contiguous block per warp (or per CTA), not per-ray gathers of scattered nodes.

### Round 13c: speculative shared-memory prefetch, one ray per thread (2026-11-20)

`-DBARNEY_WIDE_SPEC=1` (traverseWide4): after the pushes at an inner node, the nearest pushed
sibling rf[1] (the next pop when the descended child is a leaf or a miss) is copied by
cp.async.cg (L2 only) into a per-thread shared-memory slot (7 chunks [chunk][thread], swizzle
undone; or a leaf's first two triangles); a pop of that ref reads the slot. Two slots used
alternately (wait_group 1 before reuse). Debug build (`BARNEY_WIDE_SPEC_DEBUG`) checks every slot
read against global memory bit for bit: no mismatch. The image differences vs m3 are FP
re-association (the extra code changes ptxas' FMA choices): unbiased, mean ~0, worst block
1.7/255 at 20 frames vs 5.2/255 at 2 frames.

| ms/frame | 4.2M | 125M |
|---|---|---|
| m3 | 3.60 | 5.82 |
| 1 slot (wait_group 0 before reuse) | 7.24 | 9.37 |
| 2 slots | 7.18 | 9.40 |
| 2 slots, smem stack depth 8 | 7.18 | 9.43 |
| 2 slots, copies issued but never read | 7.02 | 9.16 |

ncu gen-1 m3 at 4.2M (`spec2_gen1.ncu-repz`, `spec2nr_gen1.ncu-repz`):

| | m3 | 2 slots | 2 slots, no reads |
|---|---|---|---|
| time | 1.15 ms | 2.45 ms | 2.42 ms |
| warps resident | 27 | 18.6 | 18.6 |
| L1 hit rate | 60% | 30% | 35% |
| long scoreboard / issue | 4.2 | 6.1 | 7.7 |
| issue active | 65% | 40% | 36% |
| L1 data-pipe wavefronts | 49% | 30% | 26% |
| instructions | 867M | 1154M | 990M |

The slots (7 KB/warp on top of the 4 KB stack) cut residency to 18.6 warps and take capacity
from L1: the hit rate halves and every non-speculated load waits longer, which costs more than
the pop hits save. Same limit as rounds 13/13b: per-ray staging space comes out of L1.

## Round 14: where the long-scoreboard stall sits, and prefetching that works (2026-11-20)

Profiles in `pfdeep/` (ncu `--set full --import-source`, gen-1 m3, blobs 125M). Per-instruction
stall reasons (`--page source --csv --print-source cuda,sass`, columns stall_*), de-duplicated by
SASS address and grouped by what the waiting instruction consumes (`pfdeep/cats.py`, `top_sass.py`).

Baseline (`var_base`), share of long-scoreboard samples (54% of all stall samples):

| wait point | long_sb share |
|---|---|
| node data: first box-test FFMA after the node's 7 LDG.128 | 38% (box test total 41%) |
| leaf: 1st triangle (FADD o - V0) | 21% |
| leaf: 2nd triangle (its 3 LDGs issue only after the 1st triangle's data arrived: they sit behind the `i+1 < cnt` branch, ptxas does not hoist them) | 21.5% |
| leaf: 3rd+ triangles | 6.4% |
| stack pop, TLAS, hit write | ~5% |

Node wait by path (diagnostic `BARNEY_WIDE_STALLTAG`: the next node is loaded at the end of the
descend / pop path and consumed there; +24% time, proportions only): descend 19.9%, pop 13.3% of
long_sb; pops are nearly as frequent as descends (3.33M vs 3.77M warp instructions).

Node prefetch into L1 (`prefetch.global.L1` = CCTL.E.PF1, full 128-byte node = 4 sectors):

| ms/frame | 4.2M | 125M |
|---|---|---|
| base | 3.590 | 5.806 |
| push: nearest pushed child | 3.650 | 5.847 |
| pop lookahead: entry left on top of the stack, 1 / 4 sectors | 3.640 / 3.692 | 5.854 / 5.868 |
| push + pop | 3.851 | 5.958 |

Pop lookahead: gen-1 m3 1.830 -> 1.818 ms, long_sb/issue 6.29 -> 5.88, but +7% instructions; the
pop-path wait is unchanged (13.3% -> 13.2% of long_sb). Demand L1->L2 read sectors are unchanged
(152.7M vs 152.3M) while the L2 hit rate rises 51% -> 67%: the prefetches reach L2, but the line is
not in L1 when the pop reads it (27 warps x 32 rays share an L1 already at a 52% hit rate).

What works: batched leaf loads (`BARNEY_WIDE_LEAF_BATCH`, default 2): all loads of 2 triangles
(index clamped to the leaf's last triangle) before the tests. Only in the wide-only m3 kernel without
filter (m7 with both paths: +4% from register pressure; m13's filter: alpha +6%).

| ms/frame | 4.2M | 67M | 125M |
|---|---|---|---|
| base | 3.602 | 5.211 | 5.814 |
| leaf batch 2 | 3.480 (-3.4%) | 4.931 (-5.4%) | 5.539 (-4.7%) |
| leaf batch 3 / 4 | 3.473 / 3.507 | | 5.549 / 5.615 |
| + sibling leaf pair (both nearest hits leaves: 12 loads at once) | 3.960 | | 6.433 (spills) |

Gen-1 m3 1.770 -> 1.695 ms; triangle share of long_sb 50.7% -> 45.1%. Validation (validate_r14.txt):
78/78 pass; vs round 12: blobs -3.3%, instances -2.7%, blobs+cut -8.7%, all other scenes +-0.6%.

## Round 15: the async paths on CUDA's pipeline APIs instead of hand-written cp.async (2026-11-20)

Both async experiments (K rays per thread, `AsyncTri.h`; speculative pop slot, `BARNEY_WIDE_SPEC`)
were hand-written PTX (cp.async / commit_group / wait_group). Rewritten on the CUDA APIs. ms/frame,
blobs 4.2M / 125M; m3 (default, unaffected) 3.47 / 5.54; all images match m3.

| implementation | spec slot | K=2 |
|---|---|---|
| hand-written PTX (rounds 13, 13c; K=2 used cp.async.ca) | 7.18 / 9.40 | 5.18 / 7.30 |
| `cuda::pipeline<thread_scope_thread>` + `cuda::memcpy_async(dst, src, aligned_size_t<16>(16), pipe)` | 9.04 / 11.92 | 30.0 / 36.4 |
| same + `__builtin_assume(__isShared(dst))`, `__isGlobal(src)` | 7.69 / 10.29 | 22.0 / 23.6 |
| pipeline primitives (`cuda_pipeline.h`: `__pipeline_memcpy_async(dst, src, 16)`, `__pipeline_commit`, `__pipeline_wait_prior(N)`) | 7.03 / 9.27 | 21.5 / 23.3 |
| primitives, two 8-byte copies per chunk (`BARNEY_TRI_ASYNC_CP8`, default) | | 6.85 / 9.12 |

- `cuda::memcpy_async` without address-space knowledge emits a runtime dispatch per call (QSPC.E.G =
  isspacep.global, then LDGSTS or a synchronous LD.E.128 + STS.128 fallback): the K=2 kernel had
  2,634 LD.E.128 / 2,632 STS.128 next to 1,400 LDGSTS. With the assumptions the fallback goes, but
  the copy is `for (offset < size; offset += 16)` with a runtime size
  (`__cp_async_shared_global_mechanism`), unrolled with remainders at every call site: still 1,400
  LDGSTS for ~26 copy sites. The primitives map 1:1 (40 LDGSTS in m3a2, 13 in the spec kernel).
- Both APIs hard-wire 16-byte copies to `cp.async.cg` (L1 bypass: `CpAsyncChooser<16>` in
  cuda_pipeline_helpers.h, `__cp_async_shared_global<16>` in libcu++); `.ca` only for 4/8-byte copies.
  For the K-ray kernel, where every node fetch is a cp.async, `.cg` loses the L1 hits on the upper tree
  levels (21.5 ms vs 6.85 ms with 8-byte .ca copies). The spec slot copied with .cg already.
- Hand-written `cp.async.ca` 16-byte copies remain the fastest form for the K-ray kernel (5.18 vs
  6.85: half the copy instructions); no API exposes them. None of the async variants beats m3.

## Round 16: SOL model of treelet-scheduled traversal (2026-11-20)

Real paths: `-DBARNEY_TRAV_PATHDUMP=1` records every BLAS visit (inner node / leaf, per instance
walk) of every ray of an m3 launch (`BN_PATH_DUMP=prefix BN_PATH_DUMP_FIRST=12`: frame 4's three
passes); `BN_WIDE_DUMP=prefix` writes the wide tree (blobs 4.2M: one BLAS shared by the 16
instances, 823,650 nodes). Model `treelet/treelet_sim.py`: treelets grown greedily from the root by
measured visit count (best case); a ray's path splits into segments (maximal runs in one treelet);
round k runs every live ray's k-th segment, grouped by treelet into warps of 32 (sorted by length).
Baseline: lock-step warps of 32 consecutive rays (matches ncu: gen-1 9/32 lanes).

| treelet size | gen 0 (2.09M rays) | gen 1 (2.10M) | gen 2 (0.35M) |
|---|---|---|---|
| lock-step lane efficiency | 74% | 44% | 41% |
| T=64 (8 KB): warp-steps lock-step / treelet | 0.80x | 1.02x | 0.47x |
| T=256 (32 KB) | 0.79x | 1.20x | 0.52x |
| T=1024 (128 KB) | 1.18x (lane-eff 88%) | 1.72x (76%) | 1.10x (45%) |
| T=4096 (512 KB) | 0.99x | 1.36x | 0.79x |

T=1024: 3.2 segments per ray (state save/restore each), 27 rounds per pass, ~136 segments per
treelet per round (5.4 items each). Small treelets fragment the work (rays per treelet per round
drop below a warp); large ones lengthen segments.

Top treelet coverage (share of inner-node visits in the treelet holding the root): T=256 51/46/41%,
T=1024 62/56/49%, T=4096 72/67/58% (gen 0/1/2) -- the same share L1 already serves (hit rate 55-60%).

Upper bound for the treelet scheduler, weighted by pass time (4.2M: 0.65 / 1.15 / 0.34 ms):
~1.4x on traversal, before costs the model leaves out: ray state (o, d, tmax, hit, stack) written and
read per segment (2M rays x 3.2 segments x ~100 B x 2 per pass), queueing/scheduling of 27 rounds per
pass, and treelet loads (a 128 KB treelet per ~730 node visits is more traffic than fetching the
nodes directly, so treelets would stay in L1/L2, not be staged in shared memory).

## Round 17: TMA tile::gather4 for node fetches (2026-11-20)

Microbenchmark (`tmabench/tmabench.cu`, sm_100a): each lane chases a dependent chain of random
128-byte nodes; per warp-step 32 nodes via (0) 8 x LDG.128 per lane, (1) TMA
cp.async.bulk.tensor.2d tile::gather4 (8 per warp-step, one lane issues, mbarrier complete_tx,
128B swizzle), (2) = (1) with the first 256 nodes read from a swizzled shared-memory copy.
One wave (occupancy-limited block count). ns per warp-step per SM:

| nodes | access | LDG | TMA gather4 | TMA + hot smem |
|---|---|---|---|---|
| 8 MB | uniform | 61 | 49 | |
| 134 MB | uniform | 64 | 53 | |
| 1 GB | uniform | 331 | 105 | |
| 8 MB | 50% of hops into 256 hot nodes | 20 | 290 | 319 |
| 134 MB | hot | 53 | 69 | 44 |
| 1 GB | hot | 49 | 64 | 67 |

TMA fetches whole rows much better than per-lane 16-byte loads once data is beyond L1 (3.1x from
DRAM), but serializes on hot rows (L2), where LDG hits L1.

Traversal (`-DBARNEY_TRI_ASYNC_KERNELS=1 -DBARNEY_TRI_ASYNC_TMA=1`, CUDA arch 100a, env
BARNEY_TRI_ASYNC=K): AsyncTri kernel, warp in lock-step; inner nodes below the first
BARNEY_TRI_TMA_HOT (256) of the BLAS are gathered per warp and slot with gather4 into a 4 KB
buffer (per-BLAS CUtensorMap [nodes x 32 uint32], box 32x1, 128B swizzle, built in Group.cu);
the hot nodes come from a per-block shared-memory copy; leaves keep cp.async (pipeline
primitives); lanes of another BLAS than the leader's fall back to cp.async. Block 128 threads,
smem stack depth 8. Images: K=2 identical to m3, K=1 FP noise (worst block 1.7/255 at 20 frames).

| ms/frame | 4.2M | 125M |
|---|---|---|
| m3 | 3.47 | 5.54 |
| TMA, K=1 (80 regs, 63 KB smem/block: 12 warps/SM) | 7.24 | 10.36 |
| TMA, K=2 (108 regs, 109 KB: 8 warps/SM) | 8.63 | 11.91 |

ncu gen-1 at 4.2M, K=1 (`tmabench/tma_k1_gen1.ncu-repz`): 3.50 ms (m3 1.15); long scoreboard per
issue 1.1 (m3 4.2): the node wait is mostly gone; but 1674M instructions (m3 867M), 9.2 warps
resident (m3 27), issue active 41%. Issuing the gathers costs ~280M instructions (17%: the
gather4 coordinates must be uniform registers, so the leader loads and converts 4 row indices per
instruction, ~70 warp instructions per warp-step vs 7 LDG.128), plus the lock-step loop and the
collective ballot/shuffle/mbarrier per slot step. Even at m3's occupancy the instruction overhead
would about cancel the stall reduction.

### Round 17b: TMA issue without the waterfall loop (2026-11-20)

The leader was `lane == lead`, which ptxas cannot prove to be a single thread: every UTMALDG sat in
a waterfall loop (ELECT, 6 x R2UR.BROADCAST, UTMALDG, BRA.U.ANY) plus per-coordinate clamping
(VIADDMNMX) and 4 scalar LDS: ~30 instructions per gather4. Now: `cuda::ptx::elect_sync(~0u)` picks
the issuing lane (the warp is converged there), the row list is padded to whole gather4s, and each
gather's 4 indices come from one LDS.128: ~13 instructions per gather4 (LDS.128, 4 x R2UR,
UTMALDG, loop), no waterfall. K=1: 1674M -> 1533M instructions, gen-1 3.50 -> 3.44 ms,
frame 7.24 / 10.36 -> 7.08 / 10.18 ms (m3 3.47 / 5.54). Gather issue is now ~8% of the
instructions; the rest of the excess over m3 (1533M vs 867M) is the slot framework of AsyncTri.h
(lock-step loop, ray state in shared memory, inline TLAS, three-way node source, reconvergence
NOP/BSYNC 35M, generic ST to the local stack 13M), not TMA.

## Round 18: treelet scheduler with a TMA ring, first prototype (2026-11-20)

`-DBARNEY_TRI_TREELET=1` (env BARNEY_TREELET=0 falls back to m3), `rtcore/cuda/TreeletTrace.h`:
- Group.cu `treeletRelayout`: wide BLAS = top region (subtrees > T nodes, original order) + bottom
  subtrees of <= T nodes (T=256, 32 KB), each contiguous, refs rewritten, swizzle recomputed;
  global subtree registry. Blobs 4.2M: 823,648 nodes, 2,529 top, 7,587 subtrees. m3 on the
  relaid tree: identical image, 3.462 ms (unchanged).
- kTop (thread per ray): TLAS + top region, top leaves tested at once, bottom roots to a sorted
  per-ray pending list (P=16). Rounds (4): kSelect (nearest pending subtree in front of the hit,
  histogram per subtree) -> cub scans -> chunks of <= 128 rays per subtree -> kBottom: persistent
  CTAs (128 threads), 2-stage ring, elected thread loads the next chunk's subtree with one
  cp.async.bulk (size*128 bytes, mbarrier complete_tx) while the CTA walks the current one from
  shared memory; __syncthreads + fence.proxy.async before a stage is reused. kRest finishes
  leftover subtrees with plain loads; kFinish writes hit records.
- Correct: 20-frame image vs m3 mean +0.001, worst 16x16 block 1.54/255 (traversal-order noise).

Per frame, blobs 4.2M (nsys): kBottom 4.26 ms (12 launches), kTop 2.26, kRest 0.59, select/
scan/scatter ~0.5; frame 9.2 ms vs m3 3.46.

ncu, gen 1: kTop 1.30 ms, 655M instructions, 108 regs (pending list + stacks), 11.8 warps, issue
42%, L1 hit 79% (the hot top region). kBottom rounds 0.96 / 0.58 / 0.38 ms: 86 regs, 64 KB smem per
128-thread CTA (11.7 warps), issue 28 -> 15%, lanes 9.7 -> 6.9, barrier stall 2.8 -> 10 per issue
(each chunk ends in __syncthreads: the CTA waits for its slowest ray), long scoreboard 4-6
(leaf triangles from global).

Bound: the top region holds ~half the node visits (round 16 model: 49-62% in the top 1024 nodes)
and stays per ray; even a free bottom phase leaves the top half at m3 efficiency, so the
attainable traversal gain is ~1.3x before the round/state overheads.

## Round 19: shading kernel (_shadeRays) (2026-11-20)

Baseline (4.2M, ncu): gen 0/1 0.358 / 0.305 ms, 199 regs -> 2 blocks of 128 = 7 warps/SM, issue
15/19%, long scoreboard 5.2 per issue, L2 37% of peak. Stall attribution (per-instruction): 27% of
the samples on the queue-append `atomicAdd(d_nextWritePos,1)` (up to two per thread, one global
counter), 20% on the first use of the incoming ray.

| ms/frame | 4.2M | 125M |
|---|---|---|
| before | 3.470 | 5.528 |
| BARNEY_SHADE_MIN_BLOCKS 3 (168 regs, 72 B spill) / 4 (128, 264 B) / 5 / 6 | 3.394 / 3.417 / 3.469 / 3.498 | 5.450 / 5.498 / 5.555 / 5.562 |
| warp-aggregated append only | 3.468 | 5.531 |
| both (default now) | 3.343 | 5.414 |

Warp-aggregated append (`BARNEY_SHADE_WARP_APPEND`): one atomicAdd per warp; the warp's shadow rays
in lane order, then its bounce rays -- the layout the per-thread atomics give. With 3 blocks/SM:
gen 0/1 0.299 / 0.253 ms (-16% / -17%), 10.3 warps/SM, issue 19/28%.
Validation (validate_r19.txt) 78/78; vs round 14: blobs -3.7%, instances -4.7%, alpha -1.3%,
mixed -1.9%, spheres -2.5%, volume -2.0%, blobs+cut -3.9%, mixed+cut -2.4%, others -0.4..-1.1%,
volmix+cut 0.0%.

## Round 20: a representative scene from real data (NASA LAVA capsule) (2026-11-20)

Genesis capsule, Mach 1.44, wall-modelled LES (LAVA Cartesian, Chombo HDF5, 10 AMR levels,
338K 8^3 blocks, 173M cells; finest dx 0.0037 m). `perf/data/prepare_nasa.sh`:
`nasa_iso.py` (vectorized marching tetrahedra per level on cell centres, cells covered by
the next level skipped; Mach 1.0: 37.5M triangles in ~4 min, 32.3M of them on level 9;
Mach 1.0 + 1.3: 77.9M, but 1.3 encloses the camera as a shell) and `nasa_amr.py` (the
field as blockStructured blocks, 0.7 GB). Bench scenes `nasa` and `nasavol` (perf/README.md).

opt build, one GB200, 1920x1080, 1 spp, 20 frames (images tcrt/data/nasa/*.png):

| scene | ms/frame | per frame (nsys) |
|---|---|---|
| nasa: capsule + sonic surface (37.6M tris) | 2.19 | m3 ~1.4 ms (3 passes) |
| nasavol: capsule + AMR Mach volume | 48.5 | m5 (volume traversal) ~46 ms |
| nasavol + sonic surface | 62.2 | m5 ~60 ms |

Scene build: BSField_rasterGrids (macro-cell rasterization of the AMR field) 11.3 s once.
With a volume in the frame, the AMR volume traversal (m5) is ~95% of the frame time.

Speedup on the NASA scenes (`scripts/nasa_ab.sh`, one GB200, 1080p, 1 spp, 20 frames, ms/frame):

| scene | this branch | fork before trace opts (li_p1) | upstream OptiX | upstream CUDA |
|---|---|---|---|---|
| nasa (capsule + sonic surface, 37.6M tris) | 2.11 | 5.57 | 9.17 | 16.89 |
| nasavol (capsule + AMR Mach volume) | 49.2 | 59.0 | 33.8 | 60.5 |
| nasavol + sonic surface | 61.6 | 138.1 | 66.2 | 158.0 |

Surfaces: 8.0x upstream CUDA, 4.3x upstream OptiX (images differ by traversal-order noise,
worst 16x16 block <= 2.7/255 at 20 frames). Volume only: 1.23x upstream CUDA, but upstream
OptiX is 1.45x faster than this branch (its volume path, not touched by these optimizations).
Surface + volume: 2.6x upstream CUDA, 1.07x upstream OptiX.

## Round 21: profile of the volume path on the NASA scene (2026-11-20)

nasavol (capsule + 10-level AMR Mach volume, 338K blocks), opt build: 49.2 ms/frame; upstream
OptiX 33.8. ncu (`tcrt/sol/vol/nasavol_frame.ncu-repz`), volume traversal kernel m5:

| m5 launch | rays | time | ns/ray | active lanes | warps/SM | issue | L1 hit |
|---|---|---|---|---|---|---|---|
| camera rays | 2.09M | 28.9 ms | 14 | 7.4 / 32 | 4.5 | 26% | 93% |
| first bounce | 270K | 14.6 ms | 54 | 3.2 / 32 | 6.0 | 25% | 89% |
| second bounce | 16K | 2.6 ms | 160 | 2.7 / 32 | 5.3 | 22% | 88% |

- Camera launch: 6.8G warp instructions = ~24K thread instructions per ray. 73% of the
  instructions (56% of the stall samples) are in cuBQL `fixedBoxQuery`: every Woodcock sample
  does a point query from the root of a 4-wide BVH over all 338K blocks and blends the tent basis
  functions of all overlapping blocks (all levels). DDA over the macro-cell grid 10%, the field
  interpolation itself 5.5%. Not memory-bound (L1 89-93%, L2 traffic negligible): instruction-
  and divergence-bound at minimum occupancy.
- m5: 254 registers, 2,168 B stack, 1 block of 256 = 8 warps/SM. A register cap does not compile:
  m5 calls `SplitTraceDispatch::intersectAll` as a real (non-inlined) function with 254 regs
  (ptxas: "max regcount of 128 calls function ... with regcount of 254").
- Macro cells: MC_GRID_SIZE 512 over the whole 60x151x151 domain = ~0.3 units, coarse against
  the refined capsule/wake features (finest dx 0.0037): high majorants, many null collisions.
- Scene build: BSField_rasterGrids 11.3 s (one thread per block, 512 cells each rasterized into
  the macro-cell grid with atomics; coarse cells cover many macro cells).
- Upstream OptiX (same sampler code): 32 ms per frame in optixLaunch vs ~46 ms in m5.

## Round 22: AMR volume path, hash lookup and a dedicated kernel (2026-11-20)

nasavol 48.7 -> 7.30 ms/frame (surface + volume 61.6 -> 8.79), images identical or
unbiased noise (active-range clipping changes the random sequence; checked at 100 frames,
worst 16x16 block 1.37/255).
- Block lookup table (`BlockStructuredCuBQLSampler::Lut`): Chombo-style fields (all blocks
  B^3 bricks aligned to B) get an open-addressing hash (level, brick) -> block, built on the
  host; a sample visits the 2x2x2 cells around P per level (the same contributions as the
  BVH box query), with a single-brick fast path (8 loads at fixed offsets) and 32-bit
  hashing. `BARNEY_AMR_LUT=0`: BVH query.
- m16: AMR-only worlds (triangles + block-structured volumes, no cut plane / coverage)
  run the traverse pass in their own kernel with the AMR program inline
  (`SplitTraceDispatchAmr`), capped at 32 registers (`BARNEY_AMR_MIN_BLOCKS`, default 8);
  m5 could not be capped (it calls the all-kinds dispatcher, 254 registers).
  `BARNEY_CONFIG=amrKernel=off`: m5.
- Macro-cell DDA clipped to the range of macro cells with majorant > 0 (`dda3Range`,
  `BARNEY_MC_ACTIVE=0`: full grid).
- Macro-cell rasterization: one block per AMR block, threads over cells (load 11.4 -> 0.2 s).
- Two inlining regressions found by validation and fixed: a `__forceinline__` AMR call in a
  run-time mode ternary bloated m1 (3,512 -> 4,096 SASS instructions, 2.25x slower), and two
  `traceRayT` instantiations in `TraceRays::run` made the inliner shrink m15 (89,648 ->
  14,536 instructions, +18% on spheres/mixed/tubes). The dispatcher type is now chosen at
  compile time per kernel (`TraceRays::runMode<M>`); every pre-existing kernel has its r19
  size again.

## Round 23: AMR volume to 3.5 ms (2026-11-21)

Stats (`-DBARNEY_AMR_STATS=1`, printed per m16 launch) showed where the 7.3 ms went:
- the warps' work is balanced (warp sum / (max x lanes) = 0.95), yet 3-5 of 32 lanes were
  active: the Woodcock loop nested in the DDA lambda nested in the level loop made lanes that
  leave a loop at different iterations run the expensive sample in separate passes;
- every sample visited all 10 levels (18 hash lookups) although **1.05 levels have data**:
  LAVA writes leaf-only AMR (coarse boxes under finer levels are absent: level 0 has 368 of
  400 boxes), so the `nested` early exit never applied and 95% of lookups missed.

| step (nasavol, ms/frame) | | |
|---|---|---|
| round 22 | 7.28 | |
| block's scalar offset in the hash entry (one dependent load less per level) | 7.20 | |
| DDA + Woodcock as one loop (`dda3Woodcock`, `BARNEY_VOL_FLAT`), same random sequence | 6.33 | identical image |
| level mask tree, 8^3 fanout, depth 3 (8.6 GB, 41 s build: experiment) | 3.78 | identical |
| same, depth 1 (22 MB) / depth 2 (4.3 GB) | 4.31 / 3.74 | 2.82 / 1.37 levels per sample |
| per-brick pruning sets / 26-neighbour coverage pruning (leaf-only) | 4.31 / 4.50 | 2.47 / 1.69 levels, ALU cost > savings |
| per-brick 4^3 sub-cell level masks, found via a hint level, then probing the containing levels | 4.05 | 1.18 levels, 2.5 lookups |
| hash load factor 1/8 (`BARNEY_AMR_LUT_LOAD`, default 8) | 3.95 | |
| m17: AMR resolve kernel (triangles + AMR resolve inline, no function pointers; 164 regs vs m2 254) | 3.86 | resolve 482 -> 386 us |
| traverse stores the sampled scalar in the hit record, resolve maps it (no re-sample) | **3.50** | resolve 386 -> 174 us |

Tree budget sweeps (fanout 2/4/8, 256 MB-1 GB budgets: 4.0-4.3 ms) showed that no spatial
tree is both small and precise: the level-8/9 mosaic puts 2-level bands everywhere in the
refined region; precision has to be per brick. Final scheme (`Lut` in
`BlockStructuredCuBQLSampler.h`): a depth-1 mask tree (22 MB) gives candidate levels plus a
hint level; the brick containing P on the hint level (else the next containing level) gives
the exact level set of P's sub-cell (43 MB); levels are still summed in ascending order, so
results are unchanged. Build: 0.55 s (sub-cell masks on host threads).

Result (one GB200, 1080p, 1 spp, 20 frames):

| scene | round 21 | round 22 | now | upstream OptiX | upstream CUDA |
|---|---|---|---|---|---|
| nasavol | 49.2 | 7.30 | **3.50** | 33.8 | 60.5 |
| nasavol + sonic surface | 61.6 | 8.79 | **6.83** | 66.3 | 158.9 |

Images: vs the BVH-query reference (`BARNEY_AMR_LUT=0`, 19.8 ms) one pixel differs by more
than 8/255 (as in round 22). `validate.sh`: 78/78 pass, no scene slower than r19 by more than
1% (volume scenes 1-2% faster); every pre-existing kernel has its r19 SASS size.

Per launch now (camera / bounce / bounce): m16 1.44 / 0.87 / 0.40 ms, m17 174 / 55 / 20 us.
What is left:
- m16 camera launch: 7.9 of 32 lanes active, 54% of the lanes have no volume work;
  12 Woodcock samples per collision (92% null collisions: macro cells are ~80 level-9
  cells wide around the shocks); probe misses 0.4 per sample.
- Bounce launches are one partial wave each (1,056 and 64 blocks): latency of the longest ray.
- Surface + volume: the 37.5M sonic-surface triangles cost 3.3 ms inside m16 (generic two-level
  traversal) vs ~1.4 ms in the triangles-only m3; next step is a split pass (m3 for the
  triangles, then the volume instances only, clipped to the recorded hit).
- Register cap of m16: 6 blocks is 2% faster with the surface, 1% slower without; kept at 8.
- With everything else in place, the nested loops (`-DBARNEY_VOL_FLAT=0`) cost 3.94 ms:
  the flat loop is still worth 11% (identical image).

## Round 24: triangles first in AMR worlds; straddling stencils (2026-11-21)

| change | nasavol | nasavol + sonic surface |
|---|---|---|
| round 23 | 3.47 | 6.68 |
| mode 18: m3 traces the triangles first (wide-only, skips the volume instances), then the AMR kernel traverses the volumes only, from the recorded hit and clipped to it (`BARNEY_CONFIG=amrTriFirst=off`: m16) | 3.37 | **4.44** |
| per-block table of the 7 same-level neighbours' offsets: a 2x2x2 stencil straddling brick faces (33% of levels) does one lookup + one 32-byte load instead of a hash probe per brick (`BARNEY_AMR_NBR=0`: off) | 3.14 | 4.38 |
| m16/m18 at 48 registers (`BARNEY_AMR_MIN_BLOCKS` 8 -> 5) | **3.09** | **4.21** |

- Triangles first: per frame m3 1.34 ms + m18 1.98 ms vs m16 5.47 ms (the triangles had gone
  through the generic two-level walk under m16's register cap). The volume's random numbers
  are drawn in a different traversal order: unbiased noise (worst 16x16 block 2.13 -> 1.11
  at 20 -> 100 frames, mean +0.001). The capsule-only scene uses it too (its capsule is
  triangles). Against the BVH-query reference at 100 frames: 1 / 0 pixels differ.
- Neighbour table: identical image (0 px), 11 MB.
- Macro-cell grid resolution (`BARNEY_AMR_MC_GRID`, default 512 along the longest axis):
  1024 / 1536 halve / third the camera samples (13.8 -> 7.2 -> 5.3 per collision) but the DDA
  takes more steps (4.0 -> 5.6 -> 7.2 cells per ray): 3.14 -> 2.80 ms at 1024, for ~5 GB of
  grid (vs 0.64 GB) and 1.2 s build; kept as an option, not the default. An exact two-stage
  null-collision test against a finer point-queried bound would keep the random sequence,
  but every layout costs GBs (dense fine ranges) or rebuilding on transfer-function changes.
- Lost: a per-ray cache of the last containing brick (skip tree + probe for the next sample):
  3.16 vs 3.10 ms -- camera rays take < 1 sample on average, the registers cost more.

Upstream on the same scene: nasavol + surface OptiX 66.0 ms (16x), CUDA 158.5 ms (39x).
Per frame now (nasavol): m18 ~2.2 ms, m3 (capsule) 0.38, m17 0.29, generateRays 0.21,
shadeRays 0.16.

## Round 25: closing the triangle-traversal gap -- four attempts, none kept (2026-11-21)

Fresh ncu of gen-1 m3 (blobs 4.2M): 1.21 ms, 832M warp instructions, 9.7 of 32 lanes, issue
66%, 27 warps/SM, L1 hit 62%, L1 data pipe 46% of peak, DRAM 7%. By line: inner-node box
test + sort at 13 lanes (~45% of instructions), leaf triangle tests at 3.5 lanes (~20%), pops
at 2.4-6 lanes (~10%). Long scoreboard (node and triangle loads) is the top stall.

| variant (ms/frame, blobs 4.2M / 125M) | | | gen-1 m3 |
|---|---|---|---|
| m3 (round 24) | 3.34 | 5.41 | 1.21 ms, 832M inst, 9.65 lanes |
| while-while with a postponed leaf (Aila-Laine; `-DBARNEY_WIDE_WW=1`) | 3.45 | 5.63 | 1.28 ms, 898M inst, 9.88 lanes |
| shared-memory carveout preference 25 / 40 / 50 / 75 / 100% (runtime, removed) | 3.58 / 3.39 / 3.33 / 3.40 / 3.41 | 5.70 / 5.39 / 5.32 / 5.44 / 5.44 | default = best |
| slabs ordered by the ray octant at load (`-DBARNEY_WIDE_OCT=1`): no min/max per slab pair | 3.38 | 5.59 | 1.23 ms, 790M inst (-5%), identical image |
| quantized 64-byte nodes (`-DBARNEY_WIDE_QUANT=1`, re-test) | 3.78 | 6.41 | 1.48 ms, 1,048M inst, L1 hit 62.7% |

- Postponing leaves raises lanes only 2% (bounce rays visit ~2 leaves each, too few to gather
  a warp's worth) and costs 8% instructions.
- 5% fewer instructions (octant slabs) is slower: the kernel is not issue-bound.
- Half-size nodes leave the L1 hit rate unchanged: the misses are first touches by incoherent
  bounce rays, not capacity misses; the extra decode ALU and looser boxes cost 13-18%.
- So the "1.5x" was measured against the L1 data-pipe throughput floor, which is not what
  binds: m3 is bound by the latency of first-touch node/triangle loads at the occupancy the
  64-register budget allows (27-32 warps). Ways past it change the work, not the kernel:
  fewer node visits per ray (BVH quality, e.g. spatial splits) or coherence between the rays
  in flight (regrouping, which lost twice: rounds 2 #22, 16, 18).
- Rest of the blobs frame: shadeRays 0.63 ms, resolve m8 0.43, generateRays 0.19 (36%).

## Round 26: ray queue, resolve and shading kernels (2026-11-21)

Whole-frame ncu (blobs 4.2M): outside traversal, generateRays 0.19, resolve m8 0.43 and
shadeRays 0.63 ms per frame, all long-scoreboard bound at 30-47% DRAM. Bytes per ray showed the
queue I/O: resolve gen 0 sent 853 MB L1->L2 for 2.09M rays (408 B/ray), and generateRays read
290 MB from DRAM while reading nothing through L1 -- L2 filling partially written sectors. A
144-byte ray at a 144-byte stride starts mid-sector every other ray, and every 16-byte store
is a partial-sector write.

| change | effect |
|---|---|
| `BARNEY_RAY32` (default on the cuda backend): Ray padded 144 -> 160 B (five 32-byte sectors); queue I/O and `setHit`'s tail as 32-byte accesses (`ulonglong4_32a`: 256-bit on sm_100) | generateRays 0.191 -> 0.106 ms, shadeRays 0.634 -> 0.599; blobs -2.8%, instances -3.3% |
| `normalizeSurfaceNormal` / `unpackNormal`: scale by the power of two of the largest component (exact) and multiply by `rsqrtf`, instead of 3 IEEE divisions + 1/sqrt (`BARNEY_FAST_NORMALIZE`) | resolve m8 0.435 -> 0.404 ms |
| radiance accumulation: one 16-byte vector `atomicAdd(float4*)` instead of three scalar ones | with the above, shadeRays 0.599 -> 0.569 ms |

- The first RAY32 version used `asm volatile` .v8 loads/stores with a memory clobber: it pinned
  the memory ops of the generic resolve kernel m2 (volume worlds: 0.66 -> 0.90 ms, volume
  scene +5.7%). Through the compiler-visible 32-byte type: m2 0.72 ms, volume scene 3.76 ms
  (3.71 with 144-byte rays; still -2% vs round 25 with the other changes).
- Normals now round differently, so random bounce directions diverge: noise-level image changes
  (mean signed <= 0.004/255, worst block ~1.5/255 at 20 frames).
- Lost: shade register cap 4 / 2 blocks (0.59 / 0.74 ms vs 0.57 at 3); block-level append (the
  block's shadow rays, then its bounce rays, so next-pass warps hold one kind): gen-1 traversal
  lanes 9.65 -> 9.55, no change -- mixed shadow/bounce warps are not what idles lanes.

validate.sh 78/78. vs round 25 (ms/frame): blobs 3.33 -> 3.21 (-3.5%), instances -3.9%,
blobs+cut -3.9%, zoo -3.4%, mixed -2.6%, mixed+cut -2.3%, volume -2.0%, tubes -1.9%, spheres
-1.6%, alphamix -1.5%, volmix -1.2%, alpha +0.2%. NASA: nasavol 3.06 ms, + surface 4.13 ms.
Frame now (blobs 4.2M): traversal m3 2.18, shadeRays 0.57, resolve m8 0.40, generateRays 0.11.
