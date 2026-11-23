// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "native/render/Bounce.h"
#include "rtcore/cuda/W11bTL.h"
#include "native/Camera.h"
#include "native/FromEnv.h"
#include "native/GlobalModel.h"
#include "native/fb/FrameBuffer.h"
#include "native/fb/TiledFB.h"
#include "native/render/ShadingInteraction.h"
#include "native/render/RayQueue.h"
#include "native/render/Renderer.h"
#include "native/render/World.h"
#include "native/ModelSlot.h"
#include "native/render/ResolveLean.h"
#include "native/render/CameraRay.h"
#if BARNEY_RTC_CUDA
# include "rtcore/cuda/W11cWorld.h"
# include "native/kernels/W11cIsect.h"
#endif
#if BARNEY_RTC_CUDA
# include "rtcore/cuda/W4bPdl.h"
#endif

namespace BARNEY_NS {
namespace native {

/* register cap (CUDA): 174 regs left it at 11% occupancy, latency-bound.
   3 blocks of 128 (168 regs, 72 B spill): 10 warps/SM instead of 7; with the
   warp-aggregated append below, gen 0/1 shading -16%/-17% (round 19) */
/* 1: one queue-counter atomic per warp (layout as per-thread appends) */
#ifndef BARNEY_SHADE_WARP_APPEND
# define BARNEY_SHADE_WARP_APPEND 1
#endif
#if BARNEY_RTC_CUDA
# ifndef BARNEY_SHADE_MIN_BLOCKS
#  define BARNEY_SHADE_MIN_BLOCKS 3
# endif
# define BARNEY_SHADE_BOUNDS __launch_bounds__(128,BARNEY_SHADE_MIN_BLOCKS)
#else
# define BARNEY_SHADE_BOUNDS
#endif
/* 1: worlds whose every hit is Lambertian (no volumes, all materials
   AnariMatte; host check ModelSlot::allMatte) shade with bounce<true>:
   no BSDF type switch, 115 instead of 168 registers. Not bit-identical
   to the generic kernel: ptxas contracts a few multiply-adds differently
   (bit-identical with -fmad=false), i.e. ulp-level noise. */
#ifndef BARNEY_SHADE_LAMBERT
# define BARNEY_SHADE_LAMBERT 1
#endif
/* fused resolve+shade kernel (BARNEY_SHADE_FUSED, RayQueue.h): Lambert
   bounce (0: generic bounce, bit-identical but 202 regs) and its
   register cap (5 blocks of 128: 96 regs, 20 warps/SM) */
#ifndef BARNEY_SHADE_FUSED_LAMBERT
# define BARNEY_SHADE_FUSED_LAMBERT 1
#endif
/* fused kernel: new rays/states leave through a per-warp shared-memory
   stage as contiguous full-sector stores (STAGE), skipping 32-B sectors
   of the new rays that no later kernel reads (SKIP_DEAD) */
#ifndef BARNEY_SHADE_STAGE
# define BARNEY_SHADE_STAGE 1
#endif
#ifndef BARNEY_SHADE_SKIP_DEAD
# define BARNEY_SHADE_SKIP_DEAD 0
#endif
#ifndef BARNEY_SHADE_LATE_SHFL
# define BARNEY_SHADE_LATE_SHFL 0
#endif
/* fused kernel: generation 0 gets its own kernel instance (FIRST) */
#ifndef BARNEY_SHADE_SPLIT_GEN0
# define BARNEY_SHADE_SPLIT_GEN0 1
#endif
/* fused kernel, gen 0: accumulation as plain RMW (see use) */
#ifndef BARNEY_SHADE_FB_RMW
# define BARNEY_SHADE_FB_RMW 1
#endif
/* fused kernel: hit record loads issued up front (see use) */
#ifndef BARNEY_SHADE_HOIST_HIT
# define BARNEY_SHADE_HOIST_HIT 1
#endif
/* w4c: gen>0 framebuffer accumulation as one red.global.add.v4.f32 */
#ifndef BARNEY_SHADE_FB_VRED
# define BARNEY_SHADE_FB_VRED 1
#endif
#if BARNEY_SHADE_CAMVIRT && !BARNEY_SHADE_SPLIT_GEN0
# error "BARNEY_SHADE_CAMVIRT needs the gen-0 kernel (BARNEY_SHADE_SPLIT_GEN0)"
#endif
#ifndef BARNEY_SHADE_FUSED_MIN_BLOCKS
# define BARNEY_SHADE_FUSED_MIN_BLOCKS 5
#endif
/* w4c: split G0 stores its new 32-B hot records and states per lane
   (contiguous across the warp's lanes) instead of through the smem
   stage: with CAMVIRT and no staged loads the split G0 kernel then has
   no static smem (full L1) */
#ifndef BARNEY_SHADE_SPLIT_DIRECT
# define BARNEY_SHADE_SPLIT_DIRECT 1
#endif
/* w4c: fused kernels templated on the split queue layout (no runtime
   layout branches) */
#ifndef BARNEY_SHADE_SPLIT_TEMPLATE
# define BARNEY_SHADE_SPLIT_TEMPLATE 1
#endif
#ifndef BARNEY_SHADE_FUSED_MIN_BLOCKS_G0
# define BARNEY_SHADE_FUSED_MIN_BLOCKS_G0 BARNEY_SHADE_FUSED_MIN_BLOCKS
#endif
/* w4c: the split G0 instantiation (SPLIT_DIRECT: no smem stage) at
   (128,6): 80 regs */
#ifndef BARNEY_SHADE_FUSED_MIN_BLOCKS_G0S
# define BARNEY_SHADE_FUSED_MIN_BLOCKS_G0S 6
#endif
/* w4c: CAMVIRT gen-0 hit records staged as contiguous chunks */
#ifndef BARNEY_SHADE_STAGE_HIT
# define BARNEY_SHADE_STAGE_HIT 0
#endif
#ifndef BARNEY_W11B_SBS
# define BARNEY_W11B_SBS 128
#endif
#if BARNEY_RTC_CUDA
# define BARNEY_SHADE_BOUNDS_L __launch_bounds__(128)
# define BARNEY_SHADE_BOUNDS_F __launch_bounds__(128,BARNEY_SHADE_FUSED_MIN_BLOCKS_G0)
# if BARNEY_SHADE_SPLIT_TEMPLATE && BARNEY_SHADE_SPLIT_DIRECT
#  define BARNEY_SHADE_BOUNDS_FG0 __launch_bounds__(128,SPLIT ? BARNEY_SHADE_FUSED_MIN_BLOCKS_G0S : BARNEY_SHADE_FUSED_MIN_BLOCKS_G0)
# else
#  define BARNEY_SHADE_BOUNDS_FG0 BARNEY_SHADE_BOUNDS_F
# endif
# ifndef BARNEY_SHADE_FUSED_MIN_BLOCKS_N
#  define BARNEY_SHADE_FUSED_MIN_BLOCKS_N BARNEY_SHADE_FUSED_MIN_BLOCKS
# endif
/* gen>0 fused kernel when generation 0 has its own (SPLIT_GEN0) */
# define BARNEY_SHADE_BOUNDS_FN __launch_bounds__(128,BARNEY_SHADE_FUSED_MIN_BLOCKS_N)
#else
# define BARNEY_SHADE_BOUNDS_FN
# define BARNEY_SHADE_BOUNDS_L
# define BARNEY_SHADE_BOUNDS_F
# define BARNEY_SHADE_BOUNDS_FG0
#endif
#if BARNEY_RTC_CUDA
# define BARNEY_SHADE_INLINE __forceinline__
#else
# define BARNEY_SHADE_INLINE inline
#endif
/* 1: rays through the stage; 2: also the states and hit records */
#ifndef BARNEY_SHADE_STAGE_LOAD
# define BARNEY_SHADE_STAGE_LOAD 2
#endif
#if BARNEY_RTC_CUDA && RTC_DEVICE_CODE && (BARNEY_SHADE_STAGE || BARNEY_SHADE_STAGE_LOAD)
/*! the calling warp's slice of the fused kernel's shared-memory stage
    (128-thread blocks: 4 warps x (32 rays + 32 states + 32 hit
    records) = 25 KB) */
__device__ __forceinline__ uint4 *shadeStage()
{
  __shared__ uint4 stage[4][32*(9+2)+48];
  return stage[(threadIdx.x >> 5) & 3];
}
#endif
/* split layout: the gen-0 miss color is loaded for missed rays only */
#ifndef BARNEY_RAY_SPLIT_MISSLOAD
# define BARNEY_RAY_SPLIT_MISSLOAD 0
#endif
#if BARNEY_RTC_CUDA && RTC_DEVICE_CODE && BARNEY_RAY_SPLIT
static_assert(!BARNEY_SHADE_SKIP_DEAD, "SKIP_DEAD assumes the 144-B ray layout");
/*! split layout (Ray.h): ray i's 64-B hot record */
__device__ __forceinline__ void storeRayHot(Ray *rays, int i, const Ray &r)
{
  uint4 h[RAY_HOT_CHUNKS];
  rayToHot(r,h);
  uint4 *d = rayHotPtr(rays,i);
#if BARNEY_RAY_V8 && BARNEY_RAY_SPLIT >= 2
  st256(d,h[0],h[1]);
#else
#pragma unroll
  for (int k = 0; k < RAY_HOT_CHUNKS; k++) d[k] = h[k];
#endif
}
/*! a PathState: one 256-bit access in split frames (BARNEY_RAY_V8) */
__device__ __forceinline__ void storeStateQ(PathState *s, int i, const PathState &v, bool split)
{
#if BARNEY_RAY_V8 && BARNEY_RAY_SPLIT >= 2
  if (split) { uint4 t[2]; memcpy(t,&v,32); st256(s+i,t[0],t[1]); return; }
#endif
  storeVec(s+i,v);
}
#endif
/* FIRST: generation-0 instance of the fused kernel (own kernel: the
   shared-memory stage would cost the gen>0 kernel its L1 capacity, and
   gen>0 emits few rays) */
/* DEFER (w10, RayQueue.h): G0 writes its shadow rays to deferQueue on
   counter d_deferPos instead of behind the bounce rays */
/* W13 (w13a FUSE): gen-0 instance that resolves the w11c raster's keys
   (its own instantiation: the other kernels are unchanged) */
template<bool LAMBERT, bool FUSED, bool FIRST = false, bool SPLIT = false,
         bool DEFER = false, bool W13 = false>
BARNEY_SHADE_INLINE __rtc_device void shadeRaysBody(const rtc::ComputeInterface &rt,
    World::DD world,
    Renderer::DD renderer,
    Camera::DD camera,
    vec2i fbSize,
    AccumTile *accumTiles,
    AuxTiles auxTiles,
    int accumID,
    SingleQueue readQueue,
    int numRays,
    SingleQueue writeQueue,
    int *d_nextWritePos,
    int generation,
    const LeanHitRecord *hitRecords,
    const void *accel,
    HitIDs *hitIDs,
    CamVirtArgs cv = CamVirtArgs{},
    uint32_t *w4bDone = nullptr,
    SingleQueue deferQueue = SingleQueue(),
    int *d_deferPos = nullptr)
{
#if RTC_DEVICE_CODE
#if BARNEY_W11B_TL && defined(__CUDA_ARCH__)
  W11bShadeRec _w11r((uint32_t)generation);
#endif
#if BARNEY_RTC_CUDA && defined(__CUDA_ARCH__)
  /* w11b SPEC: speculatively enqueued launch (sized from the previous
     frame): the true count (written by the end-of-shade kernel before
     the trace started), loaded here so it overlaps the w4b poll; used
     after it (below) */
  int w11bN = 0x7fffffff;
  if (FUSED && cv.w11bCnt)
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                 : "=r"(w11bN) : "l"(cv.w11bCnt) : "memory");
#endif
#if BARNEY_RTC_CUDA && BARNEY_W4B_PDL
  /* w4b: PDL-launched in the m3 tail: this warp shades the queue chunk
     (32 rays) the t-th m3 block traced (see rtcore/cuda/W4bPdl.h). tid
     is the ray's queue slot as without PDL, so everything indexed by it
     (hit records, CAMVIRT slot -> pixel) is unchanged. */
  int tid;
  if (FUSED && w4bDone && (int)__ldg(w4bDone+3) < 0) {
    // BN_W4B mode 16: plain PDL, wait for the whole m3 grid
    asm volatile("griddepcontrol.wait;" ::: "memory");
    tid = rt.getThreadIdx().x + rt.getBlockIdx().x * rt.getBlockDim().x;
  } else if (FUSED && w4bDone) {
    const int lane = rt.getThreadIdx().x & 31;
    unsigned chunk = 0;
    if (lane == 0) {
      /* static ticket (blocks are dispatched in order): one atomic per
         warp on a single counter serializes at its L2 slice */
      const unsigned nW = gridDim.x*(blockDim.x/32u);
      const unsigned t = blockIdx.x*(blockDim.x/32u) + (threadIdx.x >> 5);
      uint32_t *slot = w4bDone+4+t;
      unsigned v;
      const unsigned sl = __ldg(w4bDone+3);
      unsigned ns = sl & 0xffffu;
      const unsigned nsMax = ns << ((sl >> 16) & 15u);
      /* relaxed polling (ld.acquire is LDG + CCTL.IVALL: every poll
         would flush this SM's L1 under the m3 warps still running here);
         the hit records are loaded L2-only (.cg) below and their address
         depends on the value read here */
      while (true) {
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                     : "=r"(v) : "l"(slot) : "memory");
        if (v) break;
        __nanosleep(ns);
        ns = min(2u*ns,nsMax);
      }
      *slot = 0u;
      chunk = v - 1u;
      // the last slot is written by the last m3 block: reset its counter
      if (t == nW-1u) w4bDone[0] = 0u;
    }
    chunk = __shfl_sync(0xffffffffu,chunk,0);
    __syncwarp();
    tid = (int)(chunk*32u) + lane;
#if BARNEY_W11B_TL && defined(__CUDA_ARCH__)
    _w11r.t1 = w11bNow();
#endif
  } else
    tid = rt.getThreadIdx().x + rt.getBlockIdx().x * rt.getBlockDim().x;
#else
  const int tid = rt.getThreadIdx().x + rt.getBlockIdx().x * rt.getBlockDim().x;
#endif
#if BARNEY_RTC_CUDA && defined(__CUDA_ARCH__)
  /* w11b SPEC: a launch too small for the true count did nothing (the
     slot is consumed above; the host launches again), else shade only
     the true count (warp-uniform) */
  if (w11bN != 0x7fffffff) {
    if (w11bN > numRays) return;
    numRays = w11bN;
  }
#endif
#if BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE && BARNEY_SHADE_WARP_APPEND
  // lanes with a ray (before the early exit: all 32 lanes are here)
  const unsigned live = __ballot_sync(0xffffffffu, tid < numRays);
#endif
  if (tid >= numRays)
    return;
#if BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE
  /* split queue layout (Ray.h; fused frames only) */
#if BARNEY_RAY_SPLIT
# if BARNEY_SHADE_SPLIT_TEMPLATE
  // w4c: the fused kernels are instantiated per queue layout
  constexpr bool split = FUSED && SPLIT;
# else
  const bool split = FUSED && readQueue.raySplitCap != 0;
# endif
#else
  constexpr bool split = false;
#endif
  /* w4c CAMVIRT: gen-0 split frames recompute the camera ray, the path
     state and the miss color from the queue slot (CameraRay.h);
     generateRays wrote only the hot records for the trace */
#if BARNEY_SHADE_CAMVIRT && BARNEY_RAY_SPLIT >= 2
  const bool camVirt = FIRST && split;
#else
  constexpr bool camVirt = false;
#endif
  /* G0 full warps (STAGE_LOAD 2): ray, state and hit record all come
     through the stage as contiguous chunks */
#if BARNEY_SHADE_HOIST_HIT && BARNEY_SHADE_WARP_APPEND && BARNEY_SHADE_STAGE_LOAD >= 2
  const bool stageAll = FUSED && (FIRST || !BARNEY_SHADE_SPLIT_GEN0)
    && live == 0xffffffffu && !split && !BARNEY_RAY32
#if BARNEY_W4B_PDL
    && !w4bDone   // w4b: hit records via .cg loads (below)
#endif
    ;
#else
  constexpr bool stageAll = false;
#endif
#if BARNEY_RTC_CUDA && BARNEY_W11C && BARNEY_W13A_FUSE && BARNEY_SHADE_HOIST_HIT && defined(__CUDA_ARCH__)
  /* w13a FUSE: gen 0 after the w11c raster: hitRecords is unused, the
     slot's raster key is resolved here (below, once the ray is known) */
  const bool w13 = W13 && FIRST && cv.w13Keys != nullptr;
  unsigned w13Mask = 0u;
  uint32_t w13Tri = 0u;
#else
  constexpr bool w13 = false;
#endif
#if BARNEY_SHADE_HOIST_HIT
  // (before the ray loads: the staged ray load waits at a __syncwarp)
  uint2 h0 = {}, h1 = {}, h2 = {};
  const rtc::InstanceGroup::InstanceRecord *instRecs = nullptr;
#if BARNEY_SHADE_STAGE_HIT && BARNEY_SHADE_WARP_APPEND && BARNEY_SHADE_STAGE_LOAD
  if (camVirt && live == 0xffffffffu && !w13
#if BARNEY_W4B_PDL
      && !w4bDone   // w4b: hit records via .cg loads (below)
#endif
      ) {
    /* w4c: the warp's 32 hit records (768 B) as contiguous 16-B chunks
       through the stage (the only queue-side input left in CAMVIRT) */
    const int lane = rt.getThreadIdx().x & 31;
    uint4 *sr = shadeStage();
    const uint4 *gh = (const uint4 *)(hitRecords+(tid-lane));
    const uint4 ch0 = gh[lane];
    uint4 ch1;
    if (lane < 16) ch1 = gh[32+lane];
    asm volatile("ld.global.nc.u64 %0, [%1];"
                 : "=l"(instRecs)
                 : "l"(&((const rtc::InstanceGroup::DeviceRecord *)accel)
                       ->instanceRecords));
    sr[352+lane] = ch0;
    if (lane < 16) sr[384+lane] = ch1;
    __syncwarp();
    const uint2 *sh = (const uint2 *)(sr+352) + 3*lane;
    h0 = sh[0]; h1 = sh[1]; h2 = sh[2];
    __syncwarp();
  } else
#endif
  if (FUSED && !stageAll) {
    const uint2 *hp = (const uint2 *)(hitRecords + tid);
    /* issue the whole hit record (and the instance-record array pointer)
       with the ray loads: as plain loads, NVVM sinks h2/h0 and the
       pointer below the primID / shadow-ray branches, which adds two
       dependent memory latencies to the resolve chain. Volatile asm
       cannot be sunk into a conditional block. */
#if BARNEY_RTC_CUDA && BARNEY_W11C && BARNEY_W13A_FUSE && defined(__CUDA_ARCH__)
    if (w13) {
      // w13a: the raster key (lo = soup slot, hi = t bits) in h0 for now
      asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                   : "=r"(h0.x), "=r"(h0.y) : "l"(cv.w13Keys + tid));
      if (cv.w13BigCap) {
        // w13a BIGL: which listed big triangles touch this warp's block
        const int tileID = cv.tileLaunchOrder ? cv.tileLaunchOrder[tid >> 10] : (tid >> 10);
        const vec2i lo = cv.tileDescs[tileID].lower;
        const int wi = (tid & 1023) >> 5;
        w13Mask = w11c::bigMask(cv.w13Big,cv.w13Counter+2,cv.w13BigCap,
                                lo.x + (wi % 8)*4,lo.y + (wi / 8)*8,w13Tri);
      }
    } else
#endif
#if BARNEY_W4B_PDL
    if (w4bDone) {
      // written by the m3 still running: L2 only (see the poll above)
      asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                   : "=r"(h0.x), "=r"(h0.y) : "l"(hp));
      asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                   : "=r"(h1.x), "=r"(h1.y) : "l"(hp+1));
      asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                   : "=r"(h2.x), "=r"(h2.y) : "l"(hp+2));
    } else
#endif
    {
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(h0.x), "=r"(h0.y) : "l"(hp));
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(h1.x), "=r"(h1.y) : "l"(hp+1));
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(h2.x), "=r"(h2.y) : "l"(hp+2));
    }
    asm volatile("ld.global.nc.u64 %0, [%1];"
                 : "=l"(instRecs)
                 : "l"(&((const rtc::InstanceGroup::DeviceRecord *)accel)
                       ->instanceRecords));
  }
#endif
  PathState state;
#if BARNEY_RAY_V8 && BARNEY_RAY_SPLIT >= 2
  if (split && !camVirt) {
    uint4 t[2];
    ld256(readQueue.states+tid,t[0],t[1]);
    memcpy(&state,t,32);
  } else
#endif
  if (!stageAll && !camVirt) state = loadVec(readQueue.states+tid);
  Ray ray;
  if constexpr (FUSED) {
#if BARNEY_SHADE_CAMVIRT && BARNEY_RAY_SPLIT >= 2
   if (camVirt) {
     cameraRayOfSlot<true>(cv,camera,renderer,accumID,tid,ray,state);
#if BARNEY_RAY_SPLIT >= 2
     /* p6: m13 frames: the trace's coverage filter advanced the camera
        ray's seed in the queue state (as it advances the queue Ray's
        rngSeed in place without the split layout): shade with it */
     if (readQueue.splitRngLive) {
       const uint64_t r = readQueue.states[tid].splitRng;
       memcpy(&ray.rngSeed,&r,sizeof(r));
       state.splitRng = r;
     }
#endif
   } else
#endif
   {
    /* the hit tail is computed here, so read only [0,96): org, dir,
       tMax, rngSeed, flags, missColor. Bytes [96,144) are dead (no hit
       there yet) and leave as zeros in the bounce ray. */
    /* (RAY32: 160-B rays, 10 chunks; the staged full-warp load below
       is laid out for 144-B rays and is off: per-lane 32-B loads of
       the 32-B aligned rays already fetch whole sectors only) */
    constexpr int RCH = (int)(sizeof(Ray)/16);
    uint4 tmp[RCH];
#if BARNEY_SHADE_STAGE_LOAD && BARNEY_SHADE_WARP_APPEND
    if (!BARNEY_RAY32
        && (FIRST || !BARNEY_SHADE_SPLIT_GEN0) && live == 0xffffffffu && !split) {
      /* full warp: the warp's 32 rays are one contiguous 4.6 KB block;
         load the live chunks [0,96) of each as contiguous 16-B chunks
         (4 cache lines per request instead of ~18) through the stage */
      const int lane = rt.getThreadIdx().x & 31;
      uint4 *sr = shadeStage();
      const uint4 *g = (const uint4 *)__builtin_assume_aligned(readQueue.rays+(tid-lane),16);
      int r = lane % 9;
      uint4 c[9], cs0, cs1, ch0, ch1;
#if BARNEY_SHADE_HOIST_HIT
      if (stageAll) {
        const uint4 *gs = (const uint4 *)(readQueue.states+(tid-lane));
        const uint4 *gh = (const uint4 *)(hitRecords+(tid-lane));
        ch0 = gh[lane];
        if (lane < 16) ch1 = gh[32+lane];
        cs0 = gs[lane];
        cs1 = gs[lane+32];
        asm volatile("ld.global.nc.u64 %0, [%1];"
                     : "=l"(instRecs)
                     : "l"(&((const rtc::InstanceGroup::DeviceRecord *)accel)
                           ->instanceRecords));
      }
#endif
#pragma unroll
      for (int i = 0; i < 9; i++) {
        if (r < 6) c[i] = g[lane+32*i];
        r = r >= 4 ? r - 4 : r + 5;   // (r + 32) % 9
      }
      if (stageAll) {
        sr[288+lane] = cs0;
        sr[320+lane] = cs1;
        sr[352+lane] = ch0;
        if (lane < 16) sr[384+lane] = ch1;
      }
      r = lane % 9;
#pragma unroll
      for (int i = 0; i < 9; i++) {
        if (r < 6) sr[lane+32*i] = c[i];
        r = r >= 4 ? r - 4 : r + 5;
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 6; i++) tmp[i] = sr[lane*9+i];
      if (stageAll) {
        uint4 st[2] = { sr[288+2*lane], sr[288+2*lane+1] };
        memcpy(&state,st,sizeof(state));
        const uint2 *sh = (const uint2 *)(sr+352) + 3*lane;
#if BARNEY_SHADE_HOIST_HIT
        h0 = sh[0]; h1 = sh[1]; h2 = sh[2];
#endif
      }
      __syncwarp();
    } else
#endif
#if BARNEY_RAY_SPLIT
    if (split) {
      /* hot record (64 B, contiguous across lanes); the miss color only
         for camera rays (gen 0) */
      const uint4 *src = rayHotPtr(readQueue.rays,tid);
#if BARNEY_RAY_V8 && BARNEY_RAY_SPLIT >= 2
      ld256(src,tmp[0],tmp[1]);
#else
#pragma unroll
      for (int i = 0; i < RAY_HOT_CHUNKS; i++) tmp[i] = src[i];
#endif
#if BARNEY_RAY_SPLIT >= 2
      // rngSeed (Ray byte 32) from the state; P/normals are dead here
      tmp[2] = make_uint4((uint32_t)state.splitRng,
                          (uint32_t)(state.splitRng >> 32),0u,0u);
      tmp[3] = make_uint4(0u,0u,0u,0u);
#endif
      tmp[4] = make_uint4(tmp[1].w & 0xffffu,0u,0u,0u);
      tmp[5] = make_uint4(0u,0u,0u,0u);
#if BARNEY_SHADE_HOIST_HIT && BARNEY_RAY_SPLIT_MISSLOAD
      /* only a miss reads it (a hit overwrites the union with its BSDF):
         load it for missed camera rays only (primID = h1.x, hoisted) */
      if ((FIRST || generation == 0) && (int)h1.x < 0) {
#else
      if (FIRST || generation == 0) {
#endif
        const float4 mc
          = rayMissColors(readQueue.rays,readQueue.raySplitCap)[tid];
        tmp[4].y = __float_as_uint(mc.x);
        tmp[4].z = __float_as_uint(mc.y);
        tmp[4].w = __float_as_uint(mc.z);
        tmp[5].x = __float_as_uint(mc.w);
      }
    } else
#endif
    {
      const uint4 *src = (const uint4 *)__builtin_assume_aligned(readQueue.rays+tid,16);
#if BARNEY_RAY32
#pragma unroll
      for (int i = 0; i < 6; i += 2) ld32(src + i,tmp[i],tmp[i+1]);
#else
#pragma unroll
      for (int i = 0; i < 6; i++) tmp[i] = src[i];
#endif
    }
#pragma unroll
    for (int i = 6; i < RCH; i++) tmp[i] = make_uint4(0u,0u,0u,0u);
    memcpy(&ray,tmp,sizeof(Ray));
   }
  } else
    ray = loadVec(readQueue.rays+tid);
#if BARNEY_RTC_CUDA && BARNEY_W11C && BARNEY_W13A_FUSE && BARNEY_SHADE_HOIST_HIT && defined(__CUDA_ARCH__)
  if (w13) {
    /* w13a FUSE: as w11c::k_resolve: the soup slot's triangle test
       against this slot's camera ray (CAMVIRT recomputes it bit-exactly
       as generateRays wrote the hot record the raster tested) */
    const unsigned long long keyStored = ((unsigned long long)h0.y << 32) | h0.x;
    unsigned long long key = keyStored;
    vec3f o(ray.org.x,ray.org.y,ray.org.z), d(ray.dir.x,ray.dir.y,ray.dir.z);
    w11c::fixDir(d);
    // w13a BIGL: the listed big triangles touching this warp's block
    if (w13Mask)
      key = w11c::bigMergeMask(w13Mask,w13Tri,cv.w13TriV,o,d,
                               fminf(ray.tMax,3.402823466e38f),key);
    if (keyStored != ~0ull) cv.w13Keys[tid] = ~0ull;   // clean for the next frame
    if (key != ~0ull) {
      const uint32_t prim = (uint32_t)key;
      const float4 *tv = cv.w13TriV + 3*prim;
      const float4 A = __ldg(tv+0), B = __ldg(tv+1), C = __ldg(tv+2);
      float t, u, v;
      w11c::isect(A,B,C,o,d,w11c::tieWord(A,B,C),3.402823466e38f,t,u,v);
      h0 = make_uint2(__float_as_uint(u),__float_as_uint(v));
      h1 = make_uint2(prim,W8_SOUP_FLAG
                      | ((cv.w13OneGeom & 1u) ? 0u : __float_as_uint(A.w)));
      h2 = make_uint2(0u,(uint32_t)(key >> 32));
    } else {
      h0 = make_uint2(0u,0u);
      h1 = make_uint2(0xffffffffu,0u);
      h2 = make_uint2(0xffffffffu,__float_as_uint(ray.tMax));
    }
    if (tid == 0) *cv.w13Counter = 0;
    if (cv.w13OneGeom & 0x80000000u) {
      // BN_W13A_FUSE=2: k_resolve also wrote the hit records
      const uint2 *hp = (const uint2 *)(hitRecords + tid);
      const uint2 r0 = hp[0], r1 = hp[1], r2 = hp[2];
      const bool hit = (int)h1.x >= 0;
      bool bad = (int)r1.x >= 0 ? (!hit || r0.x != h0.x || r0.y != h0.y
                                   || r1.x != h1.x
                                   || r1.y != (h1.y & 0x7fffffffu)
                                   || r2.x != h2.x || r2.y != h2.y)
                                : (hit || r2.y != h2.y);
      if (bad) {
        static __device__ unsigned w13Bad = 0;
        if (atomicAdd(&w13Bad,1u) < 8)
          printf("w13a FUSE mismatch slot %d: fused prim %d t %08x u %08x v %08x"
                 " | k_resolve prim %d t %08x u %08x v %08x\n",tid,(int)h1.x,h2.y,
                 h0.x,h0.y,(int)r1.x,r2.y,r0.x,r0.y);
      }
    }
    h1.y &= 0x7fffffffu;
  }
#endif
#if BARNEY_RTC_CUDA && BARNEY_W8_SOUPHIT && BARNEY_W8_EARLY && BARNEY_SHADE_HOIST_HIT
  /* w8: the soup slot of a (non-occlusion) hit, issued right after the
     ray/state loads instead of inside the resolve (behind the ray's
     shadow flag): the chain hit -> instance -> soup overlaps the ray
     loads. Predicated volatile loads: not sunk, no branch. */
  float4 sA = make_float4(0.f,0.f,0.f,0.f), sB = sA, sC = sA;
  if constexpr (FUSED) {
    const uint32_t go = ((int)h1.x >= 0
                         && (h1.y & (W8_SOUP_FLAG|W8_OCC_FLAG)) == W8_SOUP_FLAG) ? 1u : 0u;
    const int ii = go ? (int)h2.x : 0;
    const float4 *tv = 0;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0;\n\t"
                 "@p ld.global.nc.u64 %0, [%2]; }"
                 : "+l"(tv) : "r"(go), "l"(&instRecs[ii].group.triV));
    tv += 3*(go ? h1.x : 0u);
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %12, 0;\n\t"
                 "@p ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%13];\n\t"
                 "@p ld.global.nc.v4.f32 {%4,%5,%6,%7}, [%13+16];\n\t"
                 "@p ld.global.nc.v4.f32 {%8,%9,%10,%11}, [%13+32]; }"
                 : "+f"(sA.x),"+f"(sA.y),"+f"(sA.z),"+f"(sA.w),
                   "+f"(sB.x),"+f"(sB.y),"+f"(sB.z),"+f"(sB.w),
                   "+f"(sC.x),"+f"(sC.y),"+f"(sC.z),"+f"(sC.w)
                 : "r"(go), "l"(tv));
  }
#endif
#if BARNEY_SHADE_FB_RMW
  /* gen 0 of the fused kernel: one camera ray per pixel in this launch
     (one pixel wave per generateRays, local single-island trace), so the
     accumulation is a plain read-modify-write instead of up to 4 float
     atomics; the read is issued here, ahead of the resolve chain */
  float4 accPre = make_float4(0.f,0.f,0.f,0.f);
  const bool fbRMW = FUSED && (FIRST || !BARNEY_SHADE_SPLIT_GEN0)
    && generation == 0 && accumID != 0;
  if (fbRMW) {
    const float4 *ap = (const float4 *)&accumTiles[state.pixelID / pixelsPerTile]
      .accum[state.pixelID % pixelsPerTile];
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(accPre.x), "=f"(accPre.y), "=f"(accPre.z), "=f"(accPre.w)
                 : "l"(ap));
  }
#endif
#if BARNEY_RTC_CUDA
  if constexpr (FUSED) {
    /* the resolve kernel (m8) was skipped: resolve the recorded hit
       here (the host checked that every hit takes the lean path, see
       ModelSlot::leanResolveOnly); same values as m8 writes */
#if !BARNEY_SHADE_HOIST_HIT
    const uint2 *hp = (const uint2 *)(hitRecords + tid);
#endif
#if !BARNEY_SHADE_HOIST_HIT
    const uint2 h0 = hp[0], h1 = hp[1], h2 = hp[2];
#endif
    const int primID = (int)h1.x;
    if (primID >= 0) {
      const float tHit = __uint_as_float(h2.y);
      if (ray.isShadowRay) {
        // occlusion only (bounce() tests hadHit())
        ray.bsdfType = PackedBSDF::TYPE_Lambertian;
        ray.tMax = tHit;
      } else {
#if BARNEY_W8_SOUPHIT
        // soup slot recorded by the traversal (W8Locality.h)
        const bool soup = (h1.y & W8_SOUP_FLAG) != 0;
        const int geomID = (int)(h1.y & ~(uint32_t)(W8_SOUP_FLAG|W8_OCC_FLAG)), instID = (int)h2.x;
#else
        const int geomID = (int)h1.y, instID = (int)h2.x;
#endif
        const auto *model
          = (const rtc::InstanceGroup::DeviceRecord *)accel;
#if BARNEY_SHADE_HOIST_HIT
        (void)model;
        const rtc::InstanceGroup::InstanceRecord &inst = instRecs[instID];
#else
        const rtc::InstanceGroup::InstanceRecord &inst
          = model->instanceRecords[instID];
#endif
#if BARNEY_W8_SOUPHIT && !(BARNEY_W8_EARLY && BARNEY_SHADE_HOIST_HIT)
        float4 sA, sB, sC;
        if (soup) {
          // issued next to the sbt/header loads: one dependent step
          // after the instance record instead of indices -> vertices
          const float4 *tv = inst.group.triV + 3*(uint32_t)primID;
          sA = __ldg(tv+0); sB = __ldg(tv+1); sC = __ldg(tv+2);
        }
#endif
        const auto *header = (const rtc::Geom::SBTHeader *)
          (inst.group.sbt + geomID * inst.group.sbtEntrySize);
        const Triangles::DD &self = *(const Triangles::DD *)(header+1);
        if (hitIDs && tHit < hitIDs[tid].depth) {
          // as m8 records them (camera rays only: no shadow rays here)
#if BARNEY_W8_SOUPHIT
          hitIDs[tid].primID = soup ? (int)__float_as_uint(sB.w) : primID;
#else
          hitIDs[tid].primID = primID;
#endif
          hitIDs[tid].instID
            = world.instIDToUserInstID
            ? world.instIDToUserInstID[instID]
            : instID;
          hitIDs[tid].objID  = self.userID;
          hitIDs[tid].depth  = tHit;
        }
#if BARNEY_W8_SOUPHIT
#ifndef BARNEY_W8_SOUP_DBGVERT
# define BARNEY_W8_SOUP_DBGVERT 0
#endif
        const LeanHit hit = (soup && !BARNEY_W8_SOUP_DBGVERT)
          ? leanMatteResolveSoup(inst,world.materials[self.materialID],
                                 sA,sB,sC,__uint_as_float(h0.x),
                                 __uint_as_float(h0.y))
          : leanMatteResolve(inst,self,world.materials[self.materialID],
                             soup ? (int)__float_as_uint(sB.w) : primID,
                             __uint_as_float(h0.x),
                             __uint_as_float(h0.y));
#else
        const LeanHit hit
          = leanMatteResolve(inst,self,world.materials[self.materialID],
                             primID,__uint_as_float(h0.x),
                             __uint_as_float(h0.y));
#endif
        leanSetHit(ray,hit,tHit);
      }
    }
  }
#endif
#else
  Ray ray = readQueue.rays[tid];
  PathState state = readQueue.states[tid];
#endif
  const float alpha =
      generation == 0 ? (ray.hadHit() ? 1.f : ray.missColor.w) : 0.f;
  const float incomingZ = ray.tMax;
  const vec3f incomingN = ray.hadHit() ? ray.getShadingNormal() : vec3f(0.f);
  vec3f fragment(0.f);
  Ray shadowRay;
  PathState shadowState;
  shadowRay.tMax = -1.f;
  bounce<LAMBERT>(world,
      renderer,
      fragment,
      ray,
      state,
      shadowRay,
      shadowState,
      generation);
#ifndef NDEBUG
  if (ray.crosshair && !ray.dbg())
    fragment = vec3f(1.f, 0.f, 0.f);
#endif
#if BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE && BARNEY_RAY_SPLIT >= 2
  if (split) {
    // split layout 2: the new rays' rngSeeds travel in their states
    memcpy(&state.splitRng,&ray.rngSeed,sizeof(state.splitRng));
    memcpy(&shadowState.splitRng,&shadowRay.rngSeed,sizeof(shadowState.splitRng));
  }
#endif
#if BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE && BARNEY_SHADE_WARP_APPEND
  {
    // one queue-counter atomic per warp instead of up to two per thread
    // (the per-thread appends serialized on the counter: 27% of the
    // kernel's stall samples). Layout as the per-thread atomics give it:
    // the warp's shadow rays in lane order, then its bounce rays
    const bool hasShadow = shadowRay.tMax > 0.f, hasBounce = ray.tMax > 0.f;
    const unsigned ms = __ballot_sync(live, hasShadow);
    const unsigned mb = __ballot_sync(live, hasBounce);
    const int lane = rt.getThreadIdx().x & 31;
    const unsigned lt = (1u << lane) - 1u;
    const int ns = __popc(ms), nbn = __popc(mb);
    const int leader = __ffs(live) - 1;
    int base = 0;
    /* DEFER: shadow rays [dbase, dbase+ns) of deferQueue, bounce rays
       [base, base+nbn) of writeQueue */
    int dbase = 0;
    if constexpr (DEFER) {
      static_assert(!DEFER || !BARNEY_SHADE_LATE_SHFL, "w10 defer: early shfl only");
      if (lane == leader) {
        if (ns  > 0) dbase = ::atomicAdd(d_deferPos, ns);
        if (nbn > 0) base  = ::atomicAdd(d_nextWritePos, nbn);
      }
      dbase = __shfl_sync(live, dbase, leader);
    } else
    if (lane == leader && ns + nbn > 0) base = ::atomicAdd(d_nextWritePos, ns + nbn);
    constexpr bool staged = BARNEY_SHADE_STAGE && FUSED
      && (FIRST || !BARNEY_SHADE_SPLIT_GEN0);
    /* LATE_SHFL: the staged path fetches the warp's base only after its
       first stage writes, which then overlap the atomic's latency */
    if (!(staged && BARNEY_SHADE_LATE_SHFL))
      base = __shfl_sync(live, base, leader);
    // per pass (0 shadow, 1 bounce): target queue and first slot
    const SingleQueue &shadowQ = DEFER ? deferQueue : writeQueue;
    const int shadowStart = DEFER ? dbase : base;
    const int bounceOfs   = DEFER ? 0 : ns;
#if BARNEY_SHADE_STAGE
    /* RAY32 (up_m6): the stage holds 144-B rays (9 chunks); 160-B rays
       leave per lane below (whole 32-B sectors, no partial-sector
       writes, see storeVec), the stage then only for split hot records */
#if BARNEY_RAY32
    constexpr bool stageRays = SPLIT && BARNEY_SHADE_SPLIT_TEMPLATE;
#else
    constexpr bool stageRays = true;
#endif
    if constexpr (FUSED && (FIRST || !BARNEY_SHADE_SPLIT_GEN0) && stageRays
                  && !(SPLIT && BARNEY_SHADE_SPLIT_TEMPLATE
                       && BARNEY_SHADE_SPLIT_DIRECT)) {
      /* stage the warp's new rays and states through shared memory and
         store them as contiguous 16-B chunks (full 32-B sectors per
         request; per-lane stores at the 144-B stride make every L2 write
         request a partial sector and cost DRAM fills). Shadow rays first,
         then bounce rays, as above. */
      uint4 *sr = shadeStage(), *ss = sr + 32*9;
      // live lanes are a prefix of the warp (tid < numRays)
      const int nl = __popc(live);
#pragma unroll 1
      for (int pass = 0; pass < 2; pass++) {
        const unsigned m = pass ? mb : ms;
        const int n = __popc(m);
        if (n == 0) continue;
        if (m & (1u << lane)) {
          const int slot = __popc(m & lt);
          uint4 tr[sizeof(Ray)/16], ts[2];
#if BARNEY_RAY_SPLIT
          if (split) {
            // 64-B hot records only (Ray.h)
            uint4 h[RAY_HOT_CHUNKS];
            if (pass) { rayToHot(ray,h); memcpy(ts,&state,sizeof(PathState)); }
            else      { rayToHot(shadowRay,h); memcpy(ts,&shadowState,sizeof(PathState)); }
#pragma unroll
            for (int i = 0; i < RAY_HOT_CHUNKS; i++) sr[slot*RAY_HOT_CHUNKS+i] = h[i];
          } else
#endif
          {
          if (pass) { memcpy(tr,&ray,sizeof(Ray)); memcpy(ts,&state,sizeof(PathState)); }
          else      { memcpy(tr,&shadowRay,sizeof(Ray)); memcpy(ts,&shadowState,sizeof(PathState)); }
#pragma unroll
          for (int i = 0; i < 9; i++) sr[slot*9+i] = tr[i];
          }
          ss[slot*2+0] = ts[0];
          ss[slot*2+1] = ts[1];
        }
        __syncwarp(live);
        const SingleQueue &wq = pass ? writeQueue : shadowQ;
        const int start = (DEFER && !pass) ? shadowStart
          : (BARNEY_SHADE_LATE_SHFL
             ? __shfl_sync(live, base, leader) : base)
          + (pass ? bounceOfs : 0);
        uint4 *gr = (uint4 *)(wq.rays + start);
        int nc = n*9;
#if BARNEY_RAY_SPLIT
        if (split) { gr = rayHotPtr(wq.rays,start); nc = n*RAY_HOT_CHUNKS; }
#endif
# if BARNEY_SHADE_SKIP_DEAD
        /* chunks nobody reads before they are rewritten: shadow rays need
           org/dir/tMax/rngSeed [0,48) (rngSeed: alpha any-hit coin flips)
           and the flags [64,80) only; bounce rays
           [0,48) + [64,96) (P/normals and the hit tail come from the
           next resolve). A dead chunk is still stored when its sector
           mate (same 32-B sector) is a live chunk of this region, so no
           request carries a partial sector that a full one would not. */
        const unsigned liveMask = pass ? 0x37u : 0x17u;
        const int par = (start*9) & 1;   // region starts mid-sector?
#  pragma unroll 1
        for (int j = lane - par; j < nc; j += nl) {
          if (j < 0) continue;
          const int r = j % 9;
          bool st = (liveMask >> r) & 1;
          if (!st) {
            const int jm = ((j + par) & 1) ? j - 1 : j + 1;
            const int rm = (r == 0 && jm < j) ? 8 : (r == 8 && jm > j) ? 0 : (jm > j ? r+1 : r-1);
            st = jm >= 0 && jm < nc && ((liveMask >> rm) & 1);
          }
          if (st) gr[j] = sr[j];
        }
# else
#  pragma unroll 1
        for (int j = lane; j < nc; j += nl) gr[j] = sr[j];
# endif
        uint4 *gs = (uint4 *)(wq.states + start);
#  pragma unroll 1
        for (int j = lane; j < 2*n; j += nl) gs[j] = ss[j];
        __syncwarp(live);
      }
    } else
#endif
    {
    if (hasShadow) {
      const int pos = shadowStart + __popc(ms & lt);
#if BARNEY_RAY_SPLIT
      if (split) storeRayHot(shadowQ.rays,pos,shadowRay); else
#endif
      storeVec(shadowQ.rays+pos,shadowRay);
#if BARNEY_RAY_SPLIT
      storeStateQ(shadowQ.states,pos,shadowState,split);
#else
      storeVec(shadowQ.states+pos,shadowState);
#endif
    }
    if (hasBounce) {
      const int pos = base + bounceOfs + __popc(mb & lt);
#if BARNEY_RAY_SPLIT
      if (split) storeRayHot(writeQueue.rays,pos,ray); else
#endif
      storeVec(writeQueue.rays+pos,ray);
#if BARNEY_RAY_SPLIT
      storeStateQ(writeQueue.states,pos,state,split);
#else
      storeVec(writeQueue.states+pos,state);
#endif
    }
    }
  }
#elif BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE
  // per-thread atomics keep the queue order the trace kernels were tuned
  // on (warp-aggregated appends regrouped shadow/bounce rays and made the
  // filtering kernel m4 3% slower on mixed+cut)
  if (shadowRay.tMax > 0.f) {
    const int pos = rt.atomicAdd(d_nextWritePos, 1);
    storeVec(writeQueue.rays+pos,shadowRay);
    storeVec(writeQueue.states+pos,shadowState);
  }
  if (ray.tMax > 0.f) {
    const int pos = rt.atomicAdd(d_nextWritePos, 1);
    storeVec(writeQueue.rays+pos,ray);
    storeVec(writeQueue.states+pos,state);
  }
#else
  if (shadowRay.tMax > 0.f) {
    const int pos = rt.atomicAdd(d_nextWritePos, 1);
    writeQueue.rays[pos] = shadowRay;
    writeQueue.states[pos] = shadowState;
  }
  if (ray.tMax > 0.f) {
    const int pos = rt.atomicAdd(d_nextWritePos, 1);
    writeQueue.rays[pos] = ray;
    writeQueue.states[pos] = state;
  }
#endif
  const int tileID = int(state.pixelID / pixelsPerTile);
  const int tileOfs = int(state.pixelID % pixelsPerTile);
  vec4f &out = accumTiles[tileID].accum[tileOfs];
  if (accumID == 0 && generation == 0) {
    out = vec4f(fragment.x, fragment.y, fragment.z, alpha);
    accumTiles[tileID].normal[tileOfs] = incomingN;
    if (auxTiles.depth)
      auxTiles.depth[tileID].f[tileOfs] = incomingZ;
    if (auxTiles.primID)
      auxTiles.primID[tileID].ui[tileOfs] = readQueue.hitIDs[tid].primID;
    if (auxTiles.objID)
      auxTiles.objID[tileID].ui[tileOfs] = readQueue.hitIDs[tid].objID;
    if (auxTiles.instID)
      auxTiles.instID[tileID].ui[tileOfs] = readQueue.hitIDs[tid].instID;
    if (auxTiles.motion && camera.haveMotionMatrices && incomingZ < 1e19f) {
      const int instID = readQueue.hitIDs[tid].instID;
      const vec3f worldHit = ray.P;
      const vec3f prevWorld =
          world.motionDeltas && instID >= 0 && instID < world.numMotionDeltas
          ? xfmPoint(world.motionDeltas[instID], worldHit)
          : worldHit;
      auto reproject = [](const float *m, vec3f p) {
        const float x = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
        const float y = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
        const float w = m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15];
        const float invW = w != 0.f ? 1.f / w : 0.f;
        return vec2f(x * invW, y * invW);
      };
      const vec2f delta = .5f
          * (reproject(camera.currViewProj, worldHit)
              - reproject(camera.prevViewProj, prevWorld));
      auxTiles.motion[tileID].mv[tileOfs] =
          vec2f(delta.x * fbSize.x, delta.y * fbSize.y);
    }
  }
#if BARNEY_SHADE_FB_RMW
  else if (fbRMW) {
    // same sums as the atomics below (each only when > 0)
    if (alpha > 0.f) accPre.w += alpha;
    if (auxTiles.depth && incomingZ < auxTiles.depth[tileID].f[tileOfs])
      auxTiles.depth[tileID].f[tileOfs] = incomingZ;
    if (fragment.x > 0.f) accPre.x += fragment.x;
    if (fragment.y > 0.f) accPre.y += fragment.y;
    if (fragment.z > 0.f) accPre.z += fragment.z;
    *(float4 *)&out = accPre;
  }
#endif
#if BARNEY_SHADE_FB_VRED && BARNEY_RTC_CUDA
  else {
    /* one 16-B vector reduction instead of up to four float atomics
       (same sums: only positive terms, zeros elsewhere) */
    if (generation == 0 && auxTiles.depth
        && incomingZ < auxTiles.depth[tileID].f[tileOfs])
      auxTiles.depth[tileID].f[tileOfs] = incomingZ;
    const float ax = fragment.x > 0.f ? fragment.x : 0.f;
    const float ay = fragment.y > 0.f ? fragment.y : 0.f;
    const float az = fragment.z > 0.f ? fragment.z : 0.f;
    const float aw = (generation == 0 && alpha > 0.f) ? alpha : 0.f;
    if (ax > 0.f || ay > 0.f || az > 0.f || aw > 0.f)
      asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                   :: "l"(&out), "f"(ax), "f"(ay), "f"(az), "f"(aw)
                   : "memory");
  }
#else
  else {
    if (generation == 0) {
      if (alpha > 0.f)
        rt.atomicAdd(&out.w, alpha);
      if (auxTiles.depth && incomingZ < auxTiles.depth[tileID].f[tileOfs])
        auxTiles.depth[tileID].f[tileOfs] = incomingZ;
    }
#if BARNEY_RTC_CUDA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    static_assert(sizeof(AccumTile) % 16 == 0 && sizeof(vec4f) == 16,
                  "accum entries must be 16-byte aligned for the vector atomic");
    // one 16-byte vector atomic instead of three scalar ones (same
    // contributions: non-positive and NaN components add nothing)
    if (fragment.x > 0.f || fragment.y > 0.f || fragment.z > 0.f)
      ::atomicAdd((float4 *)&out,
                  make_float4(fragment.x > 0.f ? fragment.x : 0.f,
                              fragment.y > 0.f ? fragment.y : 0.f,
                              fragment.z > 0.f ? fragment.z : 0.f, 0.f));
#else
    if (fragment.x > 0.f)
      rt.atomicAdd(&out.x, fragment.x);
    if (fragment.y > 0.f)
      rt.atomicAdd(&out.y, fragment.y);
    if (fragment.z > 0.f)
      rt.atomicAdd(&out.z, fragment.z);
#endif
  }
#endif
#endif
}

#define BARNEY_SHADE_PARAMS                                     \
    const rtc::ComputeInterface &rt,                            \
    World::DD world,                                            \
    Renderer::DD renderer,                                      \
    Camera::DD camera,                                          \
    vec2i fbSize,                                               \
    AccumTile *accumTiles,                                      \
    AuxTiles auxTiles,                                          \
    int accumID,                                                \
    SingleQueue readQueue,                                      \
    int numRays,                                                \
    SingleQueue writeQueue,                                     \
    int *d_nextWritePos,                                        \
    int generation
#define BARNEY_SHADE_ARGS                                       \
    rt,world,renderer,camera,fbSize,accumTiles,auxTiles,accumID,\
    readQueue,numRays,writeQueue,d_nextWritePos,generation

/* one kernel per BSDF class, each with its own register budget */
__rtc_global BARNEY_SHADE_BOUNDS void _shadeRays(BARNEY_SHADE_PARAMS)
{
#if RTC_DEVICE_CODE
  shadeRaysBody<false,false>(BARNEY_SHADE_ARGS,nullptr,nullptr,nullptr);
#endif
}
#if BARNEY_SHADE_LAMBERT
__rtc_global BARNEY_SHADE_BOUNDS_L void _shadeRaysLambert(BARNEY_SHADE_PARAMS)
{
#if RTC_DEVICE_CODE
  shadeRaysBody<true,false>(BARNEY_SHADE_ARGS,nullptr,nullptr,nullptr);
#endif
}
#endif
#if BARNEY_SHADE_FUSED && BARNEY_RTC_CUDA
/*! resolve + shade: the trace launched no resolve kernel (m8) */
#if BARNEY_SHADE_SPLIT_GEN0
/*! generation 0 (staged queue I/O, accumulation RMW) */
/* DEFER (w10): its shadow rays go to deferQueue on d_deferPos */
template<bool SPLIT, bool DEFER = false, bool W13 = false>
__rtc_global BARNEY_SHADE_BOUNDS_FG0 void _shadeRaysFusedG0(BARNEY_SHADE_PARAMS,
    const LeanHitRecord *hitRecords,
    const void *accel,
    HitIDs *hitIDs,
    CamVirtArgs cv,
    uint32_t *w4bDone,
    SingleQueue deferQueue,
    int *d_deferPos)
{
#if RTC_DEVICE_CODE
  shadeRaysBody<BARNEY_SHADE_FUSED_LAMBERT,true,true,SPLIT,DEFER,W13>(BARNEY_SHADE_ARGS,
                                                      hitRecords,accel,hitIDs,cv,
                                                      w4bDone,deferQueue,
                                                      d_deferPos);
#endif
}
#endif
template<bool SPLIT>
__rtc_global BARNEY_SHADE_BOUNDS_FN void _shadeRaysFused(BARNEY_SHADE_PARAMS,
    const LeanHitRecord *hitRecords,
    const void *accel,
    HitIDs *hitIDs,
    CamVirtArgs cv,
    uint32_t *w4bDone,
    SingleQueue /*deferQueue: G0 only*/,
    int * /*d_deferPos*/)
{
#if RTC_DEVICE_CODE
  shadeRaysBody<BARNEY_SHADE_FUSED_LAMBERT,true,false,SPLIT>(BARNEY_SHADE_ARGS,
                                                 hitRecords,accel,hitIDs,cv,
                                                      w4bDone);
#endif
}
#endif


/*! end of a generation in a kernel-only frame: publish the new ray count
    to (mapped) host memory, reset the append counter for the next
    shade, and write the next generation's trace launch params with that
    count -- replaces the count DtoH, the counter memset and the launch
    param HtoD (each a copy-engine op with several us of transition) */
__rtc_global void _endOfShade(const rtc::ComputeInterface &rt,
    int *d_count,
    int *h_count,
    uint4 *d_lp,
    TraceLPBlob lp,
    int numChunks,
    int numRaysOfs,
    int seq)
#if !RTC_DEVICE_CODE
    ;
#else
{
  const int lane = rt.getThreadIdx().x;
  const int n = *(volatile int *)d_count;
  __syncwarp();
  if (lane == 0) {
    // {count, seq} as one 8-byte store: the host polls seq and reads the
    // count from the same word (no fence needed)
    *(volatile unsigned long long *)h_count
      = (unsigned long long)(unsigned)n
      | ((unsigned long long)(unsigned)seq << 32);
    *d_count = 0;
  }
  for (int i = lane; i < numChunks; i += 32) {
    uint4 v = ((const uint4 *)lp.w)[i];
    if (i == numRaysOfs / 16)
      ((int *)&v)[(numRaysOfs % 16) / 4] = n;
    d_lp[i] = v;
  }
}
#endif

#if BARNEY_W10_DEFER
/*! w10: defer this frame's gen-0 shadow rays into the gen-2 launch?
    Only into the opaque wide kernels (gen-0 trace mode 3 or 6: gen 2
    then runs the any-hit kernel m19), and only with queue room for
    n0 + nS0 + gen-1 output (<= 4*n0) */
static bool w10Wanted(RayQueue *rq, int numRays)
{
  if (!(rq->w10TraceMode == 3 || rq->w10TraceMode == 6)) return false;
  if (4ll*numRays > (long long)rq->size) return false;
  /* BN_W10_DEFER: 0 off (checked by the caller), 1 always, 2 instance
     rule (default), 3 frame-time tuner (RayQueue::W10Tuner) */
  static const int mode = []() {
    const char *e = getenv("BN_W10_DEFER");
    return e ? atoi(e) : 2;
  }();
  if (mode == 1) return true;
  if (mode == 3)
    return rq->w10Tune.want((long long)numRays*16 + rq->w10TraceMode);
  /* instance rule: in the instanced scene (3x3 instances) the deferred
     shadow rays cost the gen-2 any-hit launch ~20% more than they saved
     in gen 1 (two-level any-hit walk), on single-BLAS worlds about the
     same, and the shade side wins */
  static const int maxInst = []() {
    const char *e = getenv("BN_W10_MAXINST");
    return e ? atoi(e) : 1;
  }();
  return rq->w10NumInstances <= maxInst;
}
#endif

void Context::shadeRaysLocally(Renderer *renderer,
    GlobalModel *model,
    Camera *camera,
    FrameBuffer *fb,
    int generation,
    uint32_t rngSeed,
    const std::function<void()> &beforeCountWait)
{
  const Camera::DD devCamera = camera->getDD();
  const vec2i fbSize = fb->getNumPixels();
  const bool konly = kernelOnlyFrame();
#if BARNEY_W11B_TL
  w11bTLBind();
#endif
#if BARNEY_W10_DEFER && BARNEY_SHADE_FUSED && BARNEY_RTC_CUDA && BARNEY_SHADE_SPLIT_GEN0
  /* w10 (RayQueue.h): defer the gen-0 shadow rays into generation 2 */
  static const bool w10On = []() {
    const char *e = getenv("BN_W10_DEFER");
    return !e || atoi(e) != 0;
  }();
  const bool w10 = konly && w10On;
#endif
  // w11b SPEC: part 2 = the shade was already launched (speculatively)
  if (w11bPart != 2)
  for (auto slotModel : model->modelSlots) {
    World *world = slotModel->world.get();
#if BARNEY_SHADE_LAMBERT
    // data-parallel: hits may come from other ranks' (non-matte) data
    const bool lambert = !topo->isDataParallel() && slotModel->allMatte()
      && !FromEnv::explicitlyDisabled("shadeLambert");
#endif
    for (auto device : *world->devices) {
      SetActiveGPU forDuration(device);
      RayQueue *rayQueue = device->rayQueue;
      if (!konly || !rayQueue->counterIsZero)
        rayQueue->resetWriteQueue();
      const int numRays = rayQueue->numActive;
      if (numRays == 0)
        continue;
      const int bs = 128, nb = divRoundUp(numRays, bs);
      SingleQueue writeQ = rayQueue->receiveAndShadeWriteQueue;
      int *writePos = rayQueue->_d_nextWritePos;
      /* w10: G0 parks its shadow rays in its own read queue behind the
         camera rays (dead once G0 read them; room for n0 + nS0 + gen-1
         output <= 4*n0); the gen-1 shade appends behind them */
      SingleQueue deferQ = SingleQueue();
      int *deferPos = nullptr;
      bool w10G0 = false;
#if BARNEY_W10_DEFER && BARNEY_SHADE_FUSED && BARNEY_RTC_CUDA && BARNEY_SHADE_SPLIT_GEN0
      w10G0 = w10 && generation == 0 && rayQueue->deferredResolve
        && w10Wanted(rayQueue,numRays);
      if (w10G0) {
        deferQ = RayQueue::w10Offset(rayQueue->traceAndShadeReadQueue,numRays);
        deferPos = rayQueue->_d_deferPos;
      }
      if (w10 && generation == 1 && rayQueue->w10Phase == 1) {
        writeQ = RayQueue::w10Offset(writeQ,rayQueue->w10Base);
        writePos = rayQueue->_d_deferPos;
      }
#endif
      TiledFB *devFB = fb->getFor(device);
      const World::DD devWorld = world->getDD(device);
      const Renderer::DD devRenderer = renderer->getDD(device);
      if (FromEnv::logQueues)
        std::cout << "#bn" << myRank() << ": ## ray queue kernel SHADE "
                  << std::endl
                  << "  from " << rayQueue->traceAndShadeReadQueue.rays << " + "
                  << rayQueue->traceAndShadeReadQueue.states << std::endl
                  << "  to " << rayQueue->receiveAndShadeWriteQueue.rays
                  << " + " << rayQueue->receiveAndShadeWriteQueue.states
                  << std::endl;
#if BARNEY_RAY_SPLIT
      // the split queue layout (Ray.h) is only understood by the fused kernel
      if (rayQueue->traceAndShadeReadQueue.raySplitCap
          && !rayQueue->deferredResolve)
        throw std::runtime_error("barney: split ray queue without the fused "
                                 "shading kernel (BARNEY_CONFIG=raySplit=off)");
#endif
#if BARNEY_SHADE_FUSED && BARNEY_RTC_CUDA
#if BARNEY_SHADE_SPLIT_TEMPLATE
      const bool sp = rayQueue->traceAndShadeReadQueue.raySplitCap != 0;
#else
      constexpr bool sp = false;
#endif
#if BARNEY_W4B_PDL
      /* w4b: chunks the m3 launch before publishes (0 = none) */
      const uint32_t w4bChunks = rtc::w4b::take(device->rtc->stream);
#endif
      if (rayQueue->deferredResolve) {
#if BARNEY_SHADE_SPLIT_GEN0
        auto *kern = (generation == 0
           ? (w10G0
              ? (sp ? &_shadeRaysFusedG0<true,true> : &_shadeRaysFusedG0<false,true>)
              : (sp ? &_shadeRaysFusedG0<true> : &_shadeRaysFusedG0<false>))
           : (sp ? &_shadeRaysFused<true> : &_shadeRaysFused<false>));
#else
        auto *kern = (sp ? &_shadeRaysFused<true> : &_shadeRaysFused<false>);
#endif
        const LeanHitRecord *hr = (const LeanHitRecord *)
          device->rtc->getTraceScratch(numRays*sizeof(LeanHitRecord));
        CamVirtArgs cv{devFB->tileDescs,devFB->tileLaunchOrder,
                       fb->renderPixels,nullptr};
#if BARNEY_W11C && BARNEY_W13A_FUSE
        {
          // w13a FUSE: the w11c raster left keys instead of hit records
          rtc::w11c::Frame &wf = rtc::w11c::frame(device->rtc);
          if (wf.fusedPending) {
            wf.fusedPending = false;
            if (generation != 0)
              throw std::runtime_error("w13a: raster keys pending outside gen 0");
            cv.w13Keys = wf.keys; cv.w13TriV = wf.triV;
            cv.w13Counter = wf.counter; cv.w13OneGeom = wf.oneGeom;
            cv.w13Big = wf.bigList; cv.w13BigCap = wf.bigCap;
#if BARNEY_SHADE_SPLIT_GEN0
            kern = (w10G0
              ? (sp ? &_shadeRaysFusedG0<true,true,true> : &_shadeRaysFusedG0<false,true,true>)
              : (sp ? &_shadeRaysFusedG0<true,false,true> : &_shadeRaysFusedG0<false,false,true>));
#else
# error "w13a FUSE needs BARNEY_SHADE_SPLIT_GEN0 (BARNEY_W13A_FUSE=0)"
#endif
          }
        }
#endif
#if BARNEY_W11B_SPEC
        if (konly && generation > 0 && w11bSpecOn())
          cv.w11bCnt = (const int *)((const char *)device->traceRays->d_lpData
                                     + traceLPNumRaysOffset());
#endif
#if BARNEY_W4B_PDL
        if (w4bChunks && w4bChunks % 4 == 0
            && (size_t)w4bChunks*32 >= (size_t)numRays) {
          const int w4bMode = rtc::w4b::mode();
          rtc::SetActiveGPU forDuration(device->rtc);
          cudaLaunchConfig_t lc = {};
          /* w11b: block size of the overlapped shade (BARNEY_W11B_SBS,
             env BN_W11B_SBS; one warp per published chunk either way):
             32-thread blocks free a warp's slot when it is done instead
             of when its 4-warp block is */
          static const int w11bSbs = []() {
            const char *e = getenv("BN_W11B_SBS");
            const int v = e ? atoi(e) : BARNEY_W11B_SBS;
            return (v == 32 || v == 64) ? v : 128;
          }();
          lc.gridDim = dim3((w4bMode & 16) ? nb : w4bChunks/(w11bSbs/32),1,1);
          lc.blockDim = dim3((w4bMode & 16) ? bs : w11bSbs,1,1);
          lc.dynamicSmemBytes = 0;
          lc.stream = device->rtc->stream;
          cudaLaunchAttribute at[1];
          at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
          at[0].val.programmaticStreamSerializationAllowed = 1;
          lc.attrs = at; lc.numAttrs = (w4bMode & 8) ? 0 : 1;
          /* explicit argument array (the kernel's ComputeInterface
             reference parameter defeats the cudaLaunchKernelEx template):
             8 zero bytes for it, it is never read */
          unsigned long long ciStore = 0ull;
          AccumTile *aT = devFB->accumTiles;
          AuxTiles xT = devFB->auxTiles;
          int accumID = (int)fb->accumID, nR = numRays, gen = generation;
          SingleQueue rQ = rayQueue->traceAndShadeReadQueue;
          SingleQueue wQ = writeQ;
          int *wp = writePos;
          SingleQueue dQ = deferQ;
          int *dP = deferPos;
          const void *acc = rayQueue->deferredAccel;
          HitIDs *hid = rayQueue->deferredHitIDs;
          uint32_t *wb = rtc::w4b::state(device->rtc->stream).buf;
          World::DD dW = devWorld; Renderer::DD dR = devRenderer;
          Camera::DD dC = devCamera; vec2i fbs = fbSize;
          void *args[] = { &ciStore,&dW,&dR,&dC,&fbs,&aT,&xT,&accumID,
                           &rQ,&nR,&wQ,&wp,&gen,&hr,&acc,&hid,&cv,&wb,
                           &dQ,&dP };
          BARNEY_CUDA_CALL(LaunchKernelExC(&lc,(const void *)kern,args));
        } else
#endif
        __rtc_launch(device->rtc,
          kern,
          nb,
          bs,
          devWorld,
          devRenderer,
          devCamera,
          fbSize,
          devFB->accumTiles,
          devFB->auxTiles,
          (int)fb->accumID,
          rayQueue->traceAndShadeReadQueue,
          numRays,
          writeQ,
          writePos,
          generation,
          hr,
          rayQueue->deferredAccel,
          rayQueue->deferredHitIDs,
          cv,
          (uint32_t *)nullptr,
          deferQ,
          deferPos);
#if BARNEY_W10_DEFER
        if (w10G0) {
          rayQueue->w10Phase = 1;
          rayQueue->w10Base  = numRays;
        }
#endif
      } else
#endif
#if BARNEY_SHADE_LAMBERT
      if (lambert)
        __rtc_launch(device->rtc,
          _shadeRaysLambert,
          nb,
          bs,
          devWorld,
          devRenderer,
          devCamera,
          fbSize,
          devFB->accumTiles,
          devFB->auxTiles,
          (int)fb->accumID,
          rayQueue->traceAndShadeReadQueue,
          numRays,
          writeQ,
          writePos,
          generation)
      else
#endif
      __rtc_launch(device->rtc,
          _shadeRays,
          nb,
          bs,
          devWorld,
          devRenderer,
          devCamera,
          fbSize,
          devFB->accumTiles,
          devFB->auxTiles,
          (int)fb->accumID,
          rayQueue->traceAndShadeReadQueue,
          numRays,
          writeQ,
          writePos,
          generation);
      rayQueue->counterIsZero = false;
    }
  }
  // w11b SPEC: part 1 = speculative shade launch only
  if (w11bPart == 1) return;
  if (konly) {
    for (auto device : *devices) {
      RayQueue *rq = device->rayQueue;
      rq->deferredResolve = false;
      int *d_count = rq->_d_nextWritePos;
#if BARNEY_W10_DEFER
      // gen 1 appended behind the deferred gen-0 shadow rays: the gen-2
      // queue is [w10Base, w10Base + count) of the new read buffer
      const bool w10Gen1 = rq->w10Phase == 1 && generation == 1;
      if (w10Gen1) d_count = rq->_d_deferPos;
      rq->w10ClearReadOfs();
#endif
      rq->swapAfterShade();
#if BARNEY_W10_DEFER
      if (w10Gen1) { rq->w10ApplyReadOfs(); rq->w10Phase = 0; }
#endif
      prepareTraceLP(model,device,generation+1,false);
      TraceLPBlob blob;
      memcpy(&blob,rq->preparedLP,sizeof(rq->preparedLP));
      static_assert(sizeof(blob) == sizeof(rq->preparedLP),"lp blob");
      __rtc_launch(device->rtc,
          _endOfShade,
          1,
          32,
          d_count,
          rq->h_numActive,
          (uint4 *)device->traceRays->d_lpData,
          blob,
          (int)divRoundUp(traceLPSize(),(size_t)16),
          traceLPNumRaysOffset(),
          ++rq->countSeq);
      rq->counterIsZero = true;
    }
    if (beforeCountWait) beforeCountWait();
#ifndef BARNEY_KONLY_POLL
# define BARNEY_KONLY_POLL 1
#endif
    for (auto device : *devices) {
      SetActiveGPU forDuration(device);
      RayQueue *rq = device->rayQueue;
#if BARNEY_KONLY_POLL
      /* wait for the count itself, not for the stream: the next launches
         queue behind the end-of-shade kernel anyway. Falls back to a
         sync when the stream is done (or failed) without the count. */
      uint64_t word = 0;
      for (int it = 1;; it++) {
        word = __atomic_load_n((uint64_t *)rq->h_numActive,__ATOMIC_ACQUIRE);
        if ((int)(word >> 32) == rq->countSeq)
          break;
        if ((it & 255) == 0
            && cudaStreamQuery(device->rtc->stream) != cudaErrorNotReady) {
          device->rtc->sync();
          word = __atomic_load_n((uint64_t *)rq->h_numActive,__ATOMIC_ACQUIRE);
          break;
        }
      }
#else
      device->rtc->sync();
      const uint64_t word
        = __atomic_load_n((uint64_t *)rq->h_numActive,__ATOMIC_ACQUIRE);
#endif
      rq->numActive = (int)(uint32_t)word;
      if (FromEnv::logQueues)
        printf("#bn: ## ray queue (kernel-only) numactive %i\n",
               rq->numActive);
    }
    return;
  }
  // count readback: issue on every device, then one wait per device
  // (the stream-ordered copy follows the shade kernel, no extra sync)
  for (auto device : *devices) {
    device->rayQueue->deferredResolve = false;
    device->rayQueue->swapAfterShade();
    device->rayQueue->issueReadNumActive();
  }
  if (beforeCountWait) beforeCountWait();
  for (auto device : *devices)
    device->rayQueue->finishReadNumActive();
}
} // namespace native
} // namespace BARNEY_NS
