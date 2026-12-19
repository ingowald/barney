# barney CUDA trace path on GB200: reproducing the experiments

Everything needed to rebuild and rerun the optimization study on branch
`opt/trace-sol`: build scripts, the benchmark app, A/B and validation scripts,
profiling recipes, the analysis/SOL-model scripts, and the full log of results
(`RESULTS.md`, rounds 1-26; `PLAN.md` is the original study).

Measured on GB200 (sm_100, no RT cores), CUDA 13.4, driver 610.57, nsys
2026.3.2.476, ncu 2026.3. Numbers in `RESULTS.md` are ms/frame at 1920x1080,
1 spp, 20 frames, one GPU unless noted.

## 1. Setup

Workspace layout (all scripts derive it from the checkout; override with `ROOT=`):

```
$ROOT/barney          this repo (branch opt/trace-sol)
$ROOT/ANARI-SDK       cloned by build_all.sh (pinned a0a3402 = v0.16.0-87)
$ROOT/install         ANARI-SDK install
$ROOT/install-gb/opt  barney, this branch      $ROOT/install-gb/li_p1  reference (commit 9cad611)
$ROOT/install-gb/var_<name>                    experiment variants (build_variant.sh)
$ROOT/bench           barney_bench binaries    $ROOT/perf-out          images, logs, profiles
```

On a GB200 node (all runs are single node; e.g. `salloc -N1 --exclusive -A <account> -p <partition>`,
then `srun --jobid=<id> --overlap -N1 -n1 --gres=gpu:4 <command>`):

```bash
mkdir ws && cd ws
git clone -b opt/trace-sol ssh://git@gitlab-master.nvidia.com:12051/aparis/barney_perf.git barney
barney/perf/scripts/build_all.sh          # ANARI, opt, li_p1 reference, barney_bench (~15 min)
barney/perf/scripts/varab.sh opt "512x256 2800x1400"   # 4.2M / 125M triangles
```

Expected: `512x256 opt 3.34 ms`, `2800x1400 opt 5.41 ms` (blobs, 4x4 grid).

## 2. The benchmark

`bench/barney_bench <lib> W H frames spp gridX gridY tessU tessV [out.ppm]` renders a
procedural scene and prints `RESULT ... : <ms> ms/frame`. Scene by `TCRT_SCENE`
(`blobs` default, `instances alpha alphamix mixed spheres tubes zoo volume volmix`,
`+cut` for a cut plane). Scene size for blobs: `tessU x tessV` per blob, 16 blobs:
`512x256` = 4.2M triangles, `2048x1024` = 67M, `2800x1400` = 125M.
Runtime config: `BARNEY_CONFIG` (the scripts use `triSAH=on`).

### Representative scene: NASA LAVA capsule (surface + volume)

Real data instead of the procedural blobs: the Genesis capsule at Mach 1.44 (LAVA
Cartesian wall-modelled LES, 10-level AMR, 338K 8^3 blocks, 173M cells), from
`Cart.000035000.hdf5` and `surf000.Cart.000009000.vtp`.
`perf/data/prepare_nasa.sh` (needs `NASA_DIR`, ~10 min) extracts:
- `mach1.tri`: the sonic surface (Mach 1.0 isosurface, marching tetrahedra on the AMR
  cell centres, covered coarse cells skipped): 37.5M triangles, the bow-shock cap and
  the turbulent wake (`perf/data/nasa_iso.py`);
- `mach.amr`: the Mach field as barney/ANARI `blockStructured` blocks (`perf/data/nasa_amr.py`).

Scenes (`export TCRT_NASA_VTP=... TCRT_NASA_TRI=... TCRT_NASA_AMR=...` as printed by
the script; the grid/tessellation arguments are ignored, pass `4 4 0 0`):
- `TCRT_SCENE=nasa`: capsule + sonic surface (triangles only);
- `TCRT_SCENE=nasavol`: capsule + Mach volume (+ the sonic surface if `TCRT_NASA_TRI` is set).
`TCRT_NASA_MAXTRIS=N` keeps an even subset of the isosurface triangles.

```bash
TCRT_SCENE=nasa LD_LIBRARY_PATH=$ROOT/install-gb/opt/lib:$ROOT/install/lib \
  $ROOT/bench/barney_bench barney_cuda 1920 1080 20 1 4 4 0 0 nasa.ppm
```

## 3. Scripts (`perf/scripts`)

| script | what |
|---|---|
| `build_all.sh` | dependencies, `opt`, reference `li_p1`, bench (`MPI=1`: also `opt_mpi_sys`) |
| `build_variant.sh NAME "-DFLAGS..."` | variant of this branch into `install-gb/var_NAME` (`ARCH=100a`, `CMX="-D..."` for CMake options); prints regs/stack/smem of m3 |
| `varab.sh "inst..." "tess..." [frames]` | A/B of installs (`opt` first: images are diffed against it) |
| `asyncab.sh "K..." "tess..."` | A/B of the async kernels in one install (`INST=var_x`, env `BARNEY_TRI_ASYNC=K`) |
| `validate.sh` + `valcheck.py NEW [OLD]` | 13 scenes x 6 configs vs the legacy kernel, noise-floor check (78 checks) |
| `frameprof.sh TAG` | ncu `--set full` of one frame (all kernels), SOL table (`GRID="4 4 2800 1400"` for 125M) |
| `capture_profiles.sh JOBID` | the shareable nsys (1 and 4 GPU) + ncu captures |
| `weak.sh`, `scale.sh` | frame time vs triangles / grid |
| `build_ucx_cuda.sh` | UCX 1.20 with CUDA into `$ROOT/deps/ucx120-cuda`: the cluster's Open MPI/UCX are not CUDA-aware, and MPI runs segfault on device-memory sends without it (`multinode/rank_wrap.sh` puts it first on the library path) |
| `multinode/` | data-parallel multi-GPU runs (`native_run.sh`: system Open MPI 4.1.6, `srun --mpi=pmix`, NCCL 2.32 in `$ROOT/deps/nccl-2.32`; `ctr_*`: inside the NVHPC 25.7 container) |

Analysis (`perf/analysis`): `stalls.py` / `cats.py` / `top_sass.py` (per-instruction
stall attribution from `ncu --import X --page source --csv --print-source cuda,sass`),
`treelet/treelet_sim.py` (treelet scheduling model), `tmabench/tmabench.cu`
(TMA gather4 microbenchmark), `solmodel/` (lock-step SOL model of round 10).

## 4. Experiments (rounds in RESULTS.md)

Default build = everything kept. Each experiment is a compile-time switch, off by
default; build it with `build_variant.sh`, then compare with `varab.sh opt var_<name>`.

| round | experiment | build | run |
|---|---|---|---|
| 14 | batched leaf loads (kept, default 2) | `build_variant.sh lb1 "-DBARNEY_WIDE_LEAF_BATCH=1"` | `varab.sh "opt var_lb1" "512x256 2800x1400"` |
| 14 | L1 prefetch, pop lookahead / push / both | `"-DBARNEY_WIDE_PREFETCH=2 -DBARNEY_WIDE_PREFETCH_SECTORS=4 -DBARNEY_WIDE_PF_PUSH=0 -DBARNEY_WIDE_PF_POP=1"` (push: `-DBARNEY_WIDE_PREFETCH_NEAREST_ONLY=1`) | varab |
| 14 | stall attribution by path (diagnostic, +24% time) | `"-DBARNEY_WIDE_STALLTAG=1"` | ncu, then `analysis/stalls.py` |
| 14 | sibling leaf pairs | `"-DBARNEY_WIDE_LEAF_PAIR=1"` | varab |
| 13 | K rays per thread, cp.async staging | `"-DBARNEY_TRI_ASYNC_KERNELS=1"` | `INST=var_x asyncab.sh "0 2 3" "512x256 2800x1400"` |
| 13 | more warps via shared-memory register spilling | `CMX=-DBARNEY_TRACE_WHOLE_PROGRAM=ON build_variant.sh sp "-DBARNEY_TRI_ASYNC_KERNELS=0 -DBARNEY_TRI_BLOCK=64 -DBARNEY_TRAVERSE_MIN_BLOCKS_TRI=24 -DBARNEY_TRI_SMEM_DEPTH=8 -DBARNEY_TRI_SMEM_SPILL=1"` | varab |
| 13b | bulk copies (`cuda::memcpy_async` + `cuda::barrier`) | `"-DBARNEY_TRI_ASYNC_KERNELS=1 -DBARNEY_TRI_ASYNC_BULK=1"` | asyncab |
| 13c | speculative shared-memory prefetch of the next pop | `"-DBARNEY_WIDE_SPEC=1"` (debug check: `-DBARNEY_WIDE_SPEC_DEBUG=1`) | varab |
| 15 | pipeline primitives, 16-byte (.cg) vs 8-byte (.ca) copies | `"-DBARNEY_TRI_ASYNC_KERNELS=1 -DBARNEY_TRI_ASYNC_CP8=0"` (default 1) | asyncab |
| 16 | treelet model from real paths | `"-DBARNEY_TRAV_PATHDUMP=1"`; run with `BN_PATH_DUMP=$OUT/dump/path BN_PATH_DUMP_FIRST=12 BN_WIDE_DUMP=$OUT/dump/wide` (6 frames) | `analysis/treelet/treelet_sim.py $OUT/dump 64 256 1024 4096` |
| 17 | TMA gather4 microbenchmark | `nvcc -O3 -std=c++17 -arch=sm_100a analysis/tmabench/tmabench.cu -o tmabench` | `./tmabench MODE NODES 200 HOT` (MODE 0 LDG, 1 TMA, 2 TMA + hot smem) |
| 17 | TMA gather4 traversal | `ARCH=100a build_variant.sh tma "-DBARNEY_TRI_ASYNC_KERNELS=1 -DBARNEY_TRI_ASYNC_TMA=1 -DBARNEY_TRI_ASYNC_BLOCK=128 -DBARNEY_TRI_ASYNC_SDEPTH=8 -DBARNEY_TRI_TMA_HOT=128"` | `INST=var_tma asyncab.sh "0 1 2" ...` |
| 18 | treelet scheduler, TMA subtree ring | `"-DBARNEY_TRI_TREELET=1"` (env `BARNEY_TREELET=0` = m3 on the treelet layout) | varab |
| 19 | shading kernel before (per-thread appends, 1 block/SM) | `"-DBARNEY_SHADE_MIN_BLOCKS=1 -DBARNEY_SHADE_WARP_APPEND=0"` | varab |
| 26 | 144-byte rays with 16-byte queue I/O (before) | `"-DBARNEY_RAY32=0"` | varab |
| 26 | normals by IEEE division + 1/sqrt (before) | `"-DBARNEY_FAST_NORMALIZE=0"` | varab |
| 25 | while-while traversal with a postponed leaf | `"-DBARNEY_WIDE_WW=1"` | varab |
| 25 | slabs ordered by ray octant at load time | `"-DBARNEY_WIDE_OCT=1"` | varab |
| 25 | quantized 64-byte wide nodes | `"-DBARNEY_WIDE_QUANT=1 -DBARNEY_TRI_ASYNC_KERNELS=0"` | varab |
| 22 | AMR: BVH point query instead of the block hash | (runtime) | `nasa_vol_ab.sh opt X=1 BARNEY_AMR_LUT=0` |
| 22 | AMR: generic volume kernel m5 instead of m16 / full macro-cell grid | (runtime) | `nasa_vol_ab.sh opt X=1 BARNEY_CONFIG=triSAH=on:amrKernel=off BARNEY_MC_ACTIVE=0` |
| 23 | AMR work counters (lookups, levels, probe misses, SIMT balance; slow) | `"-DBARNEY_AMR_STATS=1"` | run nasavol, `grep AMRSTATS` |
| 23 | DDA and Woodcock as nested loops (before) | `"-DBARNEY_VOL_FLAT=0"` | nasa_vol_ab |
| 23 | level mask: tree depth / fanout / budget, hash load | (runtime) `BARNEY_AMR_LMASK=0..3` (0: off), `BARNEY_AMR_LMASK_F=1..3` (log2), `BARNEY_AMR_LMASK_MB`, `BARNEY_AMR_LUT_LOAD` | nasa_vol_ab |
| 24 | AMR worlds with triangles: fused m16 instead of m3 + m18 | (runtime) `BARNEY_CONFIG=triSAH=on:amrTriFirst=off` | nasa_vol_ab |
| 24 | AMR straddling stencils by hash probes instead of the neighbour table; finer macro-cell grid | (runtime) `BARNEY_AMR_NBR=0`, `BARNEY_AMR_MC_GRID=1024` | nasa_vol_ab |
| 23 | m16 register cap (m17 cannot be capped: it calls the non-inlined BSDF and sampler functions) | `"-DBARNEY_AMR_MIN_BLOCKS=8"` (default 5) | nasa_vol_ab |

Variants must be compared in the same allocation: run-to-run spread is ~0.3%.
Images: `varab.sh` prints the diff against `opt`. "0 px differ" = identical; the
experiments that change traversal order show unbiased noise (mean ~0, worst
16x16 block shrinking with frame count), checked at 20 frames.

Profiles: ncu needs `TMPDIR` on a local disk; nsys reports from the compute
node's nsys (2026.3.2.476) do not open in older versions.

```bash
# one kernel of one variant, gen-1 traversal at 125M, with source correlation
export TMPDIR=/tmp/$USER-ncu CUDA_VISIBLE_DEVICES=0 TCRT_SCENE=blobs BARNEY_CONFIG=triSAH=on
LD_LIBRARY_PATH=$ROOT/install-gb/opt/lib:$ROOT/install/lib ncu --set full --import-source yes \
  -k regex:"traceRays_m3$" --launch-skip 4 --launch-count 1 -o m3_gen1 -f \
  $ROOT/bench/barney_bench barney_cuda 1920 1080 2 1 4 4 2800 1400
ncu --import m3_gen1.ncu-repz --page source --csv --print-source cuda,sass > m3.csv
python3 barney/perf/analysis/cats.py m3.csv     # stall shares by traversal category
```

Paths in RESULTS.md and PLAN.md refer to the original working tree: `tcrt/sol/*.sh`
-> `perf/scripts`, `tcrt/sol/pfdeep|treelet|tmabench|solmodel` -> `perf/analysis/...`,
`tcrt/barney_bench` -> `$ROOT/bench/barney_bench`. Profiles, dumps and images were not
committed (sizes); the commands above regenerate them.
