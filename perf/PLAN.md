# Tensor-Core Ray Tracing for barney on data-center GPUs — study, prototype, plan

*GH200 (Hopper sm_90, no RT cores), CUDA 13.4, barney @ 51746bf — 2026-11-15*

## TL;DR

1. **barney's trace kernels are not math-bound.** They are occupancy- and latency-bound. Trace is 84–92% of frame time. The `cuda` backend's `traceRays` uses **254 registers and a 2.5 KB stack**, from indirect `ah`/`ch` calls and shading inlined into traversal. That gives **12.5% theoretical occupancy**, and SM throughput is 19%. The same cuBQL traversal as a trace-only kernel runs the same rays several times faster.
2. **Ray–triangle intersection maps cleanly onto tensor cores.** The Plücker side test `side = d·M_e + m·D_e` is a dot product of a ray vector and an edge vector. For a 32-ray packet against a 64-triangle cluster, that's an `mma.m16n8k8` GEMM. FP16 in a cluster-local frame with a conservative margin, followed by FP32 refinement, gave **zero mismatches** against an FP32 reference across 5.4M rays.
3. **Measured, trace-only, on identical rays and geometry (4.18M triangles):**

   | | cuBQL (barney `cuda`-style) | **OptiX (sw traversal)** | **TC packet** | TC vs OptiX |
   |---|---|---|---|---|
   | primary (2.07M rays) | 1809 Mrays/s | 1352 | **2409** | **1.78×** |
   | diffuse bounce (1.64M) | 995 | 629 | 550 | 0.87× |

   Tensor cores, not just the restructuring, cause the win: the same packet/cluster algorithm with SIMT leaves runs at 1118 Mrays/s (TC = 2.15×). Dense leaf throughput is **1.20 T ray–tri pairs/s on TC vs 0.38 T on SIMT (3.2×)**.
4. **Packets fail on incoherent rays** (2.8 of 32 lanes active per cluster visit). The fix is to stop asking rays to be coherent and *manufacture* coherence instead. Treat each cluster as an "expert" and rays as "tokens": route (ray, cluster) pairs, sort by cluster, and run grouped GEMMs. This is MoE inference applied to ray tracing. The measured components project to **~1.75× OptiX** on incoherent rays, independent of ray coherence.
5. **Roadmap:** (P1) split trace from shade in barney's CUDA backend. This is a prerequisite and a large win by itself. (P2) A `tc` rtcore backend with packet tracing for coherent rays. (P3) A binned path for incoherent rays. (P4) Move TC up the hierarchy: GEMM routing, wgmma/tcgen05. (P5) Sci-vis primitives where brute force + TC fits best: spheres/particles, tets, curves.

---

## 1. Where barney spends its time (measured)

Scene: 16 displaced blobs + ground, **4,177,922 triangles**, 1920×1080, 1 spp, matte + directional light + ambient. Identical geometry in barney and the prototype (`scene.h`).

| backend | ms/frame | trace share (nsys) | avg trace launch | regs / stack | occupancy (theor./achieved) |
|---|---|---|---|---|---|
| barney `optix` | 18.55 | 84.4% | 4.93 ms | — | — |
| barney `cuda` (cuBQL) | 33.85 | 92.0% | 10.51 ms | **254 / 2528 B** | **12.5% / 8.3%** |

Standalone trace-only kernels on the same rays take 1.1–1.8 ms (cuBQL) and 1.5–2.6 ms (OptiX) per ~2M-ray launch. Most of barney's per-launch trace cost is therefore **not traversal**. It comes from:

- `TraceInterface::traceRay` in `barney/rtcore/cuda/TraceInterface.h` calling `header->ah(*this)` per candidate and `acceptedSBT->ch(*this)` through device function pointers. The ABI forces spills and blocks inlining.
- Closest-hit doing full material/attribute work inside the trace kernel, with a large PRD (`Ray`).

Barney is already wavefront (generate → trace → shade over a ray queue). So the trace kernel can return a compact hit record and leave shading to `shadeRays`. That split is both the first win and the precondition for any tensor-core traversal kernel.

## 2. The core reformulation: intersection as GEMM

**Plücker test as a matrix product.** Ray row (8 halves): `[d̂ (3), m = o_local × d̂ (3), 1, 0]`. Edge column per triangle edge `e = (a→b)` in cluster-local coords: `[M = a × b (3), D = b − a (3), 0, bias]`. Then `S = R · E` gives all ray×edge side values. A ray passes through a triangle iff its 3 sides share a sign. We don't need `t` here: the identity `s0+s1+s2 = d·n` exists, but `t` is only computed for candidates.

**Fragment design (prototype, `mma.sync.m16n8k8.f16 → f32`).**
- One warp = 32 rays = 2 m-tiles. One cluster = 8-triangle groups.
- Per group: **3 MMAs per m-tile, one per edge, with the same A fragment**. The three accumulators then hold the *same (ray, tri) pairs in the same thread*, so the sign test is thread-local with no shuffles.
- B fragments are pre-swizzled at build time, so each lane does three coalesced 32-bit loads per group. No shared memory is needed for B.
- K-slot 6 = bias makes padding triangles a guaranteed miss (`s = (1,−1,0)`). K-slot 7 does the same for inactive rays. Masking costs zero instructions.

**Precision strategy.**
- Each cluster gets its own frame (center, 1/half-extent), and the ray direction is normalized. All Plücker quantities are then O(1), so FP16 input rounding is bounded (~1e-3 of cluster size).
- The test is made conservative with a per-cluster margin, `ε = 8·2⁻¹¹·(max|M| + 2·max|D|)`.
- Survivors (**1.3 candidates/ray** primary, **2.3** bounce) get **exact FP32 Möller–Trumbore**, the same code as the baseline, with `atomicMin` on packed `(t, slot)` in shared memory.
- Result: 0 false misses and 0 false hits over all 5.4M test rays. The 49 "prim" differences vs OptiX are shared-edge ties between OptiX's watertight test and Möller–Trumbore.

## 3. Prototype results (`tcrt/tcrt.cu`)

Trace-only, GH200, median of 10, same rays for every kernel, validated against `simt_bvh`.

| kernel | primary | bounce (pixel order) | bounce (sorted) |
|---|---|---|---|
| `simt_bvh` — cuBQL binary BVH, per-ray (barney `cuda` style) | 1.146 ms / 1809 Mr/s | 1.651 / 995 | 1.783 / 921 |
| `optix` — OptiX GAS, closest hit, no any-hit | 1.534 / 1352 | 2.613 / 629 | 2.599 / 632 |
| `simt_packet` — warp packets + clusters, SIMT leaves (ablation) | 1.856 / 1118 | 6.51 / 252 | 8.27 / 199 |
| **`tc_packet`** — warp packets + clusters, **TC leaves** | **0.861 / 2409** | 2.98 / 550 | 3.34 / 492 |

Packet stats, primary: 28.4 node visits/warp, 3.0 cluster visits/warp, 14.6 active lanes per cluster visit. Bounce: 21.6 cluster visits/warp with only 2.8 active lanes, which is why it fails.

Cluster size sweep, primary: CS=32 → 2340 Mr/s, **CS=64 → 2409**, CS=128 → 2148. A median-split build instead of SAH collapses to 1835 Mr/s (12.9 candidates/ray). Cluster quality matters.

Cost model for the binned (cluster-major) design:

| component | measured |
|---|---|
| dense TC leaf (full 32-ray tiles) | **1.20 T ray–tri pairs/s** (SIMT: 0.38 T) |
| bin sort, 17-bit cluster key + ray id | 8M pairs in 0.234 ms (34 G pairs/s) |
| routing over cluster tree (SIMT, per ray), bounce rays | 0.84 ms, 3.59 pairs/ray (no culling) · 0.35 ms, 1.85 pairs/ray (oracle t_max) |

Projected binned bounce: 0.84 + 0.19 + 0.31 + ~0.15 overhead ≈ **1.5 ms → ~1.1 Grays/s (≈1.75× OptiX, ≈1.1× cuBQL)**. Routing then dominates, which motivates Phase 4.

Memory and build: cluster scene 458 MB (FP16 fragments + FP32 triangle copy + nodes) vs OptiX compacted GAS 436 MB. The cluster build is a 650 ms *host* prototype vs 8.5 ms (OptiX) and 12.7 ms (cuBQL), and needs a GPU port.

## 4. What did not work / what we learned

- **Packets on incoherent rays:** TC utilization ~9%. Sorting rays by octant+Morton(origin) made it *worse*: origins coherent, directions not.
- **The leaf epilogue, not the MMA, is the limiter.** Per pair it's 4 FMNMX + 2 FSETP vs ~24 MACs on TC. Half2 epilogues, f16 accumulation and LOP3 sign-bit tricks are next.
- **Tensor cores don't fix latency.** They pay off only after the algorithm is restructured into dense tiles: big leaves, packets or binning. Do the restructuring first.
- **OptiX on a card without RT cores is beatable** even by a simple cuBQL BVH (1809 vs 1352 Mr/s primary). It is not the bar to clear; a good SIMT traversal is.

## 5. Plan

### P1 — Trace/shade split in barney's CUDA backend (prerequisite, low risk)
> **P1 landed (fork branch `p1/trace-shade-split`): all surface types, alpha, cut planes and macro-cell volumes.** 1.06–4.1× per frame on GB200 across 12 scenes, matching legacy images; faster than barney_optix on every opaque scene (1.2–3.6×), tied on alpha. Still legacy: iso-surfaces, non-opaque user geometry. The remaining traverse-kernel gap to standalone cuBQL is data layout, which P2's cluster BVH replaces (see experiments/README.md).
> **Validated on GB200 (experiments/README.md):** split + no indirect calls in the traversal loop = **12.47 vs 30.81 ms/frame (2.47×), faster than barney_optix (15.60)**, pixel-identical. One remaining indirect call keeps 254 regs (only 1.44×), so P1 = defer shading **and** devirtualize all trace-loop dispatch.
- `rtc::cuda::TraceInterface::traceRay`: pure traversal into a compact `HitRecord {t, primID, geomID, instID, u, v}`. Triangles are intersected inline. User geoms keep an intersect callback, but **any-hit only for geoms that declare one** (alpha/coverage).
- Run closest-hit as a separate wavefront kernel over hit records, sorted by geomID/material to cut divergence. barney's `shadeRays` already exists, so CH becomes a "materialize hit" stage before it.
- Target: trace kernel ≤64 regs, no stack, ≥50% occupancy. Expected trace launch time: from ~10.5 ms toward the 1.1–1.7 ms the standalone kernel shows. That would be the **largest single speedup available**, before any tensor cores.
- Deliverable: barney_cuda faster than barney_optix on GH200 for this scene. Verify with `barney_bench` + nsys.

### P2 — `tc` rtcore backend, coherent path
> **v1 landed (fork commit ed1f35c, `BARNEY_CONFIG=tcTrace=on`):** GPU-built cluster BLAS + tensor-core packet kernel for camera rays in opaque triangle-only worlds, two-level (instancing) included. GB200: camera-ray launch 2.0x faster than the tuned SIMT kernel; frame 9.38 vs 10.50 ms (blobs), 3.21x vs original barney; images match legacy (49-61 px). Round 2: any-hit shadow rays (kept, -5%); tensor-core shadow rays (dropped, slower); far-camera precision bug found and fixed with a per-ray margin (+2.5% cost). Net tcTrace gain over split is now 1.0-1.09x per frame; the remaining frame time is dominated by incoherent gen>=1 traversal -> P3.
- New backend `barney/rtcore/tc` reusing `cudaCommon`. Cluster BLAS built **on GPU**: cuBQL SAH with leaf=64, then a kernel that writes local frames, ε and pre-swizzled fragments. Refit for animated meshes.
- Two-level: TLAS traversal stays SIMT (few instances). Each BLAS uses the TC packet kernel.
- Coherence classifier in the ray queue: primary rays and coherent shadow rays go to packets. Everything else goes to SIMT for now, P3 later.
- Correctness suite: adversarial precision tests (far rays, sliver triangles, huge coordinate offsets, shared-edge watertightness, coplanar triangles) to turn the empirical margin into a proven bound.

### P3 — Binned, cluster-major path for incoherent rays ("rays as tokens, clusters as experts")
> **Prototyped and stopped at the gate (experiments/README.md):** exact and fully fused, but 2.16 ms vs 1.62 ms for per-ray cuBQL on 1.64M bounce rays (0.75x); best case with free binning ~1.12x. Per-ray routing over the cluster tree alone costs 56% of a full per-ray traversal. cuBLAS is no alternative: GEMM + sign test is 9-13x slower than the fused leaf (slower than SIMT).
- Round 1 (probe): SIMT routing to the first cluster per ray, then sort, grouped TC leaves, and a `tmax` bound.
- Round 2: routing with the bound, sort, grouped TC. This is exact closest hit. Measured oracle routing cost (0.35 ms) suggests round 2 is cheap.
- Use one warp per (cluster, 32-ray tile) with tile descriptors from RLE + scan, which is the grouped-GEMM scheduler from MoE kernels.
- Target: ≥1.5× OptiX on diffuse bounces, with throughput independent of ray coherence.

### P4 — Tensor cores up the hierarchy and at full rate
- **GEMM routing:** a 64-ary tree whose node tests are also GEMMs. Bounding-sphere test with ray row `[d, −o·d, −2o, 1]` and sphere columns `[c, 1, 0…]`, `[0…, c, |c|²−r²]`: the same algebra as k-NN distance GEMMs. Breadth-first and binned per level, so the whole traversal is grouped GEMMs plus sorts. This attacks the routing cost that dominates P3.
- **Throughput:** `mma.sync` is not Hopper's full-rate path. Move leaves to `wgmma` (warpgroup, B from SMEM via TMA-loaded clusters) on Hopper and `tcgen05` on Blackwell. Also try a half2 / f16-accumulate epilogue and INT8 quantized node tests.
- Fold `t` into the GEMM (4th column = plane numerator) to cull candidates beyond the current `tmax` before refinement.

### P5 — Primitives where brute force + TC is the natural fit (barney's sci-vis core)
- **Spheres / particles:** ray–sphere is exactly the distance-GEMM form. MD/cosmology particle clouds with millions of overlapping spheres are where BVHs struggle and dense tests shine.
- **Unstructured tets (umesh):** point-in-tet barycentrics are a 4×4 matrix times `[p,1]`. Batched sample points × candidate tets is a GEMM.
- **Cylinders/capsules/curves**, and isosurfaces via cluster-local polynomial fits.

### Risks / open questions
- **Precision bound:** the margin is empirical (4× safety). It needs a rigorous derivation and an adversarial test set before production.
- **Shading cost** becomes the bottleneck once trace is fast. P1's sorted CH stage is needed anyway.
- **Build time / memory:** fragments cost 48 B/tri. The FP32 triangle copy (48 B/tri) can become an index fetch to reach parity with OptiX.
- **Novelty:** I found no published work casting ray–primitive intersection as tensor-core GEMMs. The closest is arXiv 2601.19647 (convex-hull filtering using RT and tensor cores). A targeted literature review is still warranted before claiming it.

## 6. Reproduce

```bash
cd /lustre/aparis/research/tc_rendering
./build/build_all.sh                  # ANARI-SDK + barney (cuda+optix) -> install/
# barney optix backend must be built with CUDA 13.3 -> install133/ (driver JITs PTX <= 9.3)
cd tcrt && make all && make bench     # prototype: all kernels, validation, cost model
make bench-barney                     # end-to-end barney baselines
```
Files: `scene.h` (shared scene), `tcrt.cu` (all kernels + cluster build), `optix_baseline.h` / `optix_programs.cu` (trace-only OptiX), `barney_bench.cpp` (ANARI harness), `results_cs64.txt` (raw output of the run above), `prof/` (nsys/ncu reports).
