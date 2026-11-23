// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// #include <owl/owl.h>
#include "rtcore/cudaCommon/ComputeInterface.h"
#include "rtcore/cuda/TraceKernel.h"
#include "rtcore/cuda/Group.h"

#include "rtcore/cuda/ProgramInterface.h"
#include "rtcore/cuda/W4bPdl.h"
#include "rtcore/cuda/W11bTL.h"
#include "rtcore/cudaCommon/Device.h"

#include <cuBQL/bvh.h>
#if defined(__CUDACC__)
# include <cuda_pipeline.h>
# include <cuda/barrier>
# include <cuda/ptx>
#endif
#if defined(__CUDACC__) && BARNEY_W3B_LPT
# include <cub/cub.cuh>
# include <thrust/iterator/counting_iterator.h>
# include <thrust/iterator/transform_iterator.h>
# include <map>
# include <cstring>
# include <cstdio>
#endif
#if defined(__CUDACC__) && BARNEY_TRI_TREELET
# include <cub/cub.cuh>
# include <algorithm>
#endif
#include <cuBQL/math/Ray.h>
#include <cuBQL/queries/triangleData/Triangle.h>
#include <cuBQL/queries/triangleData/math/rayTriangleIntersections.h>
#include <cuBQL/traversal/rayQueries.h>
#include "rtcore/cuda/TCTrace.h"
#if defined(BARNEY_TRAV_STATS) && BARNEY_TRAV_STATS
# include <vector>
# include <algorithm>
# include <cstdio>
# include <cstdlib>
#endif

namespace BARNEY_NS {
  namespace rtc {

    /*! fallback dispatcher: knows no user geometry kinds */
    struct NoUserGeomDispatch {
      static inline __device__ bool intersect(int kind, TraceInterface &ti)
      { return false; }
      static inline __device__ bool intersectAll(int kind, TraceInterface &ti)
      { return false; }
      template<bool FAST = false>
      static inline __device__ void filterHit(int kind, bool isTriangles,
                                              TraceInterface &ti)
      {}
      static inline __device__ bool resolveTriangles(TraceInterface &ti)
      { return false; }
      static inline __device__ bool resolveAmr(int kind, TraceInterface &ti)
      { return false; }
      static inline __device__ bool resolveUser(int kind, TraceInterface &ti)
      { return false; }
    };

    inline __device__
    void TraceInterface::traceRay(rtc::AccelHandle _world,
                                  vec3f org,
                                  vec3f dir,
                                  float t0,
                                  float t1,
                                  void *prdPtr)
    { traceRayT<NoUserGeomDispatch>(_world,org,dir,t0,t1,prdPtr); }

    /*! split trace, triangles-only worlds (mode 3): traverse and record
        the closest hit with all traversal state in locals. The generic
        path keeps that state in this TraceInterface, whose address
        escapes into callbacks, so every access is a local-memory load or
        store (ncu: ~10x the local traffic of a standalone cuBQL kernel).
        Same BVH walk and the same triangle test as the generic path. */
#ifndef BARNEY_TRI_TRAVERSE_V2
# define BARNEY_TRI_TRAVERSE_V2 1
#endif
#ifndef BARNEY_TRAV_STATS
# define BARNEY_TRAV_STATS 0
#endif
#if BARNEY_TRAV_STATS
    /*! [counter*32 + lane]: 0 rays, 1 wide inner-node visits, 2 leaf
        visits, 3 triangle tests (lane-spread to limit atomic contention) */
    static __device__ unsigned long long g_travStats[4*32];
    /*! w11d: the same 4 counters for occlusion (shadow) rays only */
    static __device__ unsigned long long g_travOcc[4];
# define BN_TRAV_OCC(i,occ) { if (occ) atomicAdd(&::BARNEY_NS::rtc::g_travOcc[i],1ull); }
    /*! per ray (launch order): [0] flags (1 = traced, 2 = occlusion
        ray), [1] inner visits, [2] leaf visits, [3] triangle tests */
    enum { BN_STAT_MAXRAYS = 1<<22 };
    static __device__ uint16_t g_rayStat[4][BN_STAT_MAXRAYS];
# define BN_TRAV_STAT(i)                                                \
    { atomicAdd(&::BARNEY_NS::rtc::g_travStats[(i)*32+(threadIdx.x&31)],1ull); \
      const uint32_t g_ = blockIdx.x*blockDim.x+threadIdx.x;            \
      if ((i) > 0 && g_ < BN_STAT_MAXRAYS) ::BARNEY_NS::rtc::g_rayStat[i][g_]++; }
# define BN_TRAV_RAYFLAGS(f)                                            \
    { const uint32_t g_ = blockIdx.x*blockDim.x+threadIdx.x;            \
      if (g_ < BN_STAT_MAXRAYS) ::BARNEY_NS::rtc::g_rayStat[0][g_] = (f); }
#else
# define BN_TRAV_STAT(i)
# define BN_TRAV_RAYFLAGS(f)
# define BN_TRAV_OCC(i,occ)
#endif
/* BARNEY_AMR_STATS: work counters of the AMR volume kernel (m16):
   [0] volume tests [1] DDA cells [2] DDA cells with majorant > 0
   [3] Woodcock samples [4] levels sampled [5] single-brick levels
   [6] multi-brick levels [7] hash lookups; printed after each m16 launch */
#ifndef BARNEY_AMR_STATS
# define BARNEY_AMR_STATS 0
#endif
#if BARNEY_AMR_STATS
    /* [8..11]: SIMT load balance of the per-lane work (DDA cells + levels
       sampled): sum of lane work, sum of warp max x lanes, busy lanes, lanes */
    static __device__ unsigned long long g_amrStats[16];
    static __device__ unsigned g_amrWork[1<<22];
    inline __device__ unsigned &amrWorkSlot()
    {
      const unsigned gid = ((blockIdx.y*gridDim.x+blockIdx.x)*blockDim.y
                            + threadIdx.y)*blockDim.x + threadIdx.x;
      return g_amrWork[gid & ((1u<<22)-1)];
    }
# define BN_AMR_STAT(i,n)                                                \
    { atomicAdd(&::BARNEY_NS::rtc::g_amrStats[i],(unsigned long long)(n)); \
      if ((i) == 1 || (i) == 4) ::BARNEY_NS::rtc::amrWorkSlot() += (n); }
# define BN_AMR_WORK_BEGIN(M) if (M == 16 || M == 18) ::BARNEY_NS::rtc::amrWorkSlot() = 0;
# define BN_AMR_WORK_END(M)                                             \
    if (M == 16 || M == 18) {                                           \
      const unsigned m = __activemask();                                \
      const unsigned w = ::BARNEY_NS::rtc::amrWorkSlot();               \
      const unsigned s = __reduce_add_sync(m,w), x = __reduce_max_sync(m,w); \
      const unsigned b = __popc(__ballot_sync(m,w > 0)), l = __popc(m); \
      if (((threadIdx.y*blockDim.x+threadIdx.x) & 31) == __ffs(m)-1) { \
        atomicAdd(&::BARNEY_NS::rtc::g_amrStats[8],(unsigned long long)s); \
        atomicAdd(&::BARNEY_NS::rtc::g_amrStats[9],(unsigned long long)x*l); \
        atomicAdd(&::BARNEY_NS::rtc::g_amrStats[10],(unsigned long long)b); \
        atomicAdd(&::BARNEY_NS::rtc::g_amrStats[11],(unsigned long long)l); \
      }                                                                 \
    }
#else
# define BN_AMR_WORK_BEGIN(M)
# define BN_AMR_WORK_END(M)
# define BN_AMR_STAT(i,n)
#endif
/* BARNEY_TRAV_PATHDUMP: record the visit sequence of the first
   BN_PD_RAYS rays of every m3 launch (treelet model, tcrt/sol/treelet):
   per BLAS walk 0xffffffff, tree id (wide array address >> 7), then each
   visited ref (inner node index, or leaf ref) */
#ifndef BARNEY_TRAV_PATHDUMP
# define BARNEY_TRAV_PATHDUMP 0
#endif
#if BARNEY_TRAV_PATHDUMP
    enum { BN_PD_RAYS = 1<<21, BN_PD_LEN = 128 };
    static __device__ uint32_t *g_pathBuf;   // cudaMalloc'd (BN_PATH_PREPARE)
    static __device__ uint32_t g_pathLen[BN_PD_RAYS];
# define BN_PATH(v)                                                     \
    { const uint32_t g_ = blockIdx.x*blockDim.x+threadIdx.x;            \
      if (g_ < BN_PD_RAYS) {                                            \
        const uint32_t n_ = ::BARNEY_NS::rtc::g_pathLen[g_];            \
        if (n_ < BN_PD_LEN)                                             \
          ::BARNEY_NS::rtc::g_pathBuf[(size_t)g_*BN_PD_LEN+n_] = (v);   \
        ::BARNEY_NS::rtc::g_pathLen[g_] = n_+1; } }
#else
# define BN_PATH(v)
#endif
#ifndef BARNEY_GENERIC_TRAVERSE_V2
# define BARNEY_GENERIC_TRAVERSE_V2 1
#endif
/* generic split kernels whose enterBlas walks BLASes with a 4-wide BVH */
#ifndef BARNEY_WIDE_HOOK_ALL
# define BARNEY_WIDE_HOOK_ALL 1
#endif
#if BARNEY_WIDE_QUANT
/* quantized nodes are decoded only by the triangles-only walk (m3/m9/
   m13); the generic walk (wideForEachPrim) reads full-precision nodes,
   so the generic kernels keep cuBQL's binary BLAS */
# define BARNEY_WIDE_HOOK_MODE(m) false
#elif BARNEY_WIDE_HOOK_ALL
# define BARNEY_WIDE_HOOK_MODE(m) ((m) == 1 || (m) == 5 || (m) == 12 || (m) == 16)
#else
# define BARNEY_WIDE_HOOK_MODE(m) ((m) == 5 || (m) == 16)
#endif
#if BARNEY_TRI_TRAVERSE_V2
    /*! lean two-level traversal for the triangles-only kernel (mode 3).
        Versus cuBQL's generic shrinkingRayQuery (same tree, same
        triangle test, same hits):
        - the traversal stack lives in shared memory (TRI_SMEM_DEPTH
          entries per thread, overflow to a local array): cuBQL's two
          64-entry local stacks (768 B/thread) thrash L1 at 1024
          threads/SM and go to L2;
        - entries are the far child's node index + entry distance; its
          admin is reloaded on pop (an L1 hit: the node was just read);
        - slab test as one FMA per plane (org*rcp precomputed);
        - the prim record (geomID, primID) is read once, after
          traversal, for the final hit only. */
    namespace tri {
      /*! the m3 kernel is a 1D launch of BLOCK threads: a warp is 32
          consecutive queue entries (an 8x4 pixel tile for camera rays) */
#ifndef BARNEY_TRI_BLOCK
# define BARNEY_TRI_BLOCK 32
#endif
#ifndef BARNEY_TRI_SMEM_DEPTH
# define BARNEY_TRI_SMEM_DEPTH 16
#endif
      enum { SMEM_DEPTH = BARNEY_TRI_SMEM_DEPTH,
             LOCAL_DEPTH = 64 - BARNEY_TRI_SMEM_DEPTH,
             BLOCK = BARNEY_TRI_BLOCK };
      using Node = cuBQL::bvh3f::Node;

      struct NodePair { float4 a0, a1, b0, b1; };

      /*! slab test of one child; true iff [tin,tout] overlaps [t0,t1] */
      __device__ __forceinline__
      bool slab(const float4 &p, const float4 &q,
                const vec3f &rcp, const vec3f &ood,
                float t0, float t1, float &tin)
      {
        // p = (lo.x, lo.y, lo.z, hi.x), q = (hi.y, hi.z, admin)
        const float lx = fmaf(p.x,rcp.x,-ood.x), hx = fmaf(p.w,rcp.x,-ood.x);
        const float ly = fmaf(p.y,rcp.y,-ood.y), hy = fmaf(q.x,rcp.y,-ood.y);
        const float lz = fmaf(p.z,rcp.z,-ood.z), hz = fmaf(q.y,rcp.z,-ood.z);
        tin = fmaxf(fmaxf(fminf(lx,hx),fminf(ly,hy)),fmaxf(fminf(lz,hz),t0));
        const float tout
          = fminf(fminf(fmaxf(lx,hx),fmaxf(ly,hy)),fminf(fmaxf(lz,hz),t1));
        return tin <= tout;
      }

      __device__ __forceinline__ uint64_t adminOf(const float4 &q)
      { return ((uint64_t)__float_as_uint(q.w) << 32) | __float_as_uint(q.z); }

      __device__ __forceinline__ uint64_t loadAdmin(const Node *nodes, uint32_t i)
      {
        const uint2 a = __ldg((const uint2 *)&nodes[i].admin);
        return ((uint64_t)a.y << 32) | a.x;
      }
      __device__ __forceinline__ uint32_t countOf(uint64_t admin)
      { return (uint32_t)(admin >> Node::offset_bits); }
      __device__ __forceinline__ uint32_t offsetOf(uint64_t admin)
      { return (uint32_t)(admin & ((1ull << Node::offset_bits)-1)); }

      /*! branchless Moller-Trumbore on (v0, e1, e2); same barycentric
          convention as cuBQL's test (P = v0 + u*e1 + v*e2) */
      __device__ __forceinline__
      bool intersectMT(const float4 &V0, const float4 &E1, const float4 &E2,
                       const vec3f &o, const vec3f &d, float t0, float t1,
                       float &t, float &u, float &v)
      {
        const vec3f e1(E1.x,E1.y,E1.z), e2(E2.x,E2.y,E2.z);
        const vec3f pv = cross(d,e2);
        const float det = dot(e1,pv);
        const float inv = 1.f/det;
        const vec3f tv = o - vec3f(V0.x,V0.y,V0.z);
        u = dot(tv,pv) * inv;
        const vec3f qv = cross(tv,e1);
        v = dot(d,qv) * inv;
        t = dot(e2,qv) * inv;
        return (det != 0.f) & (u >= 0.f) & (v >= 0.f) & (u+v <= 1.f)
          & (t > t0) & (t < t1);
      }

      /*! w9a (BARNEY_W9A_TRI): the triangle accept test of the fast
          (rcp.approx) tests with fewer ALU-pipe compares. 1: no det != 0
          (det == 0 gives inv = +-inf, so t = +-inf or NaN, which fails
          t0 < t < t1 anyway: bit-identical); 2: as 1, and
          u >= 0 & v >= 0 & u+v <= 1 as min3(u, v, 1-(u+v)) >= 0
          (FMNMX3 + one FSETP instead of three FSETP; 1-(u+v) >= 0 iff
          u+v <= 1 exactly; FMNMX3 drops a NaN u/v only where inv is not
          finite, which the t test rejects) */
#ifndef BARNEY_W9A_TRI
# define BARNEY_W9A_TRI 1
#endif
      __device__ __forceinline__ bool triAccept(float det, float u, float v,
                                                float t, float t0, float t1)
      {
#if BARNEY_W9A_TRI == 2
        return (fminf(fminf(u,v),1.f-(u+v)) >= 0.f) & (t > t0) & (t < t1);
#elif BARNEY_W9A_TRI == 1
        return (u >= 0.f) & (v >= 0.f) & (u+v <= 1.f) & (t > t0) & (t < t1);
#else
        return (det != 0.f) & (u >= 0.f) & (v >= 0.f) & (u+v <= 1.f)
          & (t > t0) & (t < t1);
#endif
      }

      __device__ __forceinline__ float rcpApprox(float x)
      { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

      /*! intersectMT with an approximate reciprocal of the determinant
          (one MUFU instead of the IEEE division and its slow path) */
      __device__ __forceinline__
      bool intersectMTfast(const float4 &V0, const float4 &E1, const float4 &E2,
                           const vec3f &o, const vec3f &d, float t0, float t1,
                           float &t, float &u, float &v)
      {
        const vec3f e1(E1.x,E1.y,E1.z), e2(E2.x,E2.y,E2.z);
        const vec3f pv = cross(d,e2);
        const float det = dot(e1,pv);
        const float inv = rcpApprox(det);
        const vec3f tv = o - vec3f(V0.x,V0.y,V0.z);
        u = dot(tv,pv) * inv;
        const vec3f qv = cross(tv,e1);
        v = dot(d,qv) * inv;
        t = dot(e2,qv) * inv;
        return triAccept(det,u,v,t,t0,t1);
      }

      /*! w4d (BARNEY_W4D_TIE4): intersectMTfast with the batch's zero wz
          as the addend of the leading product of each cross-product
          component (a free FMUL -> FFMA): every instruction that reads e1
          or e2 depends on wz, so the leaf tie no longer adds wz to e2 in
          place (-6 FADD per batch; 2: v0 untied too, -12). The fma order
          replicates the contraction of intersectMTfast (owl cross/dot:
          a.y*b.z-b.y*a.z -> fma(a.y,b.z,-(b.y*a.z)); a.x*b.x+a.y*b.y+a.z*b.z
          -> fma(a.z,b.z,fma(a.x,b.x,a.y*b.y))): t, u, v are bit-identical
          up to the sign of exact zeros */
#ifndef BARNEY_W4D_TIE4
# define BARNEY_W4D_TIE4 2  // w4d: default 2 (kept)
#endif
      __device__ __forceinline__
      bool intersectMTtie(const float4 &V0, const float4 &E1, const float4 &E2,
                          const vec3f &o, const vec3f &d, float wz, float t0, float t1,
                          float &t, float &u, float &v)
      {
        const vec3f e1(E1.x,E1.y,E1.z), e2(E2.x,E2.y,E2.z);
        auto dt = [](const vec3f &a, const vec3f &b)
        { return fmaf(a.z,b.z,fmaf(a.x,b.x,a.y*b.y)); };
        // pv = cross(d,e2)
        const vec3f pv(fmaf(d.y,e2.z,-fmaf(e2.y,d.z,wz)),
                       fmaf(d.z,e2.x,-fmaf(e2.z,d.x,wz)),
                       fmaf(d.x,e2.y,-fmaf(e2.x,d.y,wz)));
        const float det = dt(e1,pv);
        const float inv = rcpApprox(det);
        const vec3f tv(o.x - V0.x, o.y - V0.y, o.z - V0.z);
        u = dt(tv,pv) * inv;
        // qv = cross(tv,e1)
        const vec3f qv(fmaf(tv.y,e1.z,-fmaf(e1.y,tv.z,wz)),
                       fmaf(tv.z,e1.x,-fmaf(e1.z,tv.x,wz)),
                       fmaf(tv.x,e1.y,-fmaf(e1.x,tv.y,wz)));
        v = dt(d,qv) * inv;
        t = dt(e2,qv) * inv;
        return triAccept(det,u,v,t,t0,t1);
      }

      /*! prefetch of pushed children (BARNEY_WIDE_PREFETCH: 1 = into L2,
          2 = into L1; BARNEY_WIDE_PREFETCH_SECTORS 32-byte sectors of an
          inner node, the first triangle of a leaf) */
#ifndef BARNEY_WIDE_PREFETCH
# define BARNEY_WIDE_PREFETCH 0
#endif
#ifndef BARNEY_WIDE_PREFETCH_SECTORS
# define BARNEY_WIDE_PREFETCH_SECTORS 1
#endif
/* 1: prefetch only the nearest pushed child (the next pop) */
#ifndef BARNEY_WIDE_PREFETCH_NEAREST_ONLY
# define BARNEY_WIDE_PREFETCH_NEAREST_ONLY 0
#endif
/* 1: when the two nearest hit children are both leaves, test both at
   once (their first two triangles' loads issued together) instead of
   pushing the second */
#ifndef BARNEY_WIDE_LEAF_PAIR
# define BARNEY_WIDE_LEAF_PAIR 0
#endif
/* tie every test of a leaf batch to all of the batch's loads (see
   traverseWide4): 0 off, 2 via o/d, 3 via v0/e2 in place (default) */
#ifndef BARNEY_WIDE_LEAF_TIE
# define BARNEY_WIDE_LEAF_TIE 3
#endif
/* 1: read the stack top for the pop after a leaf with its triangle loads */
/* w2c: with BARNEY_WIDE_SWZ=1 (four 256-bit node loads), tie every
   slab FFMA to all four loads (see loadWideTie) */
#ifndef BARNEY_W2C_TIE
# define BARNEY_W2C_TIE 1
#endif
#ifndef BARNEY_WIDE_LEAF_POPSPEC
# define BARNEY_WIDE_LEAF_POPSPEC 1
#endif
/* 1: terminateOnHit carried in bit 0 of the BLAS stack base */
#ifndef BARNEY_WIDE_TERM_BIT
# define BARNEY_WIDE_TERM_BIT 1
#endif
/* 1: test every slot of a leaf batch (see traverseWide4) */
#ifndef BARNEY_WIDE_LEAF_UNCOND
# define BARNEY_WIDE_LEAF_UNCOND 1
#endif
/* leaf triangles loaded in batches of this many (1 = one at a time) */
#ifndef BARNEY_WIDE_LEAF_BATCH
# define BARNEY_WIDE_LEAF_BATCH 2
#endif
/* experiments (round 25, both slower, off): BARNEY_WIDE_WW = while-while
   traversal with a postponed leaf; BARNEY_WIDE_OCT = slabs ordered by
   the ray octant at load time (no per-pair min/max) */
#ifndef BARNEY_WIDE_WW
# define BARNEY_WIDE_WW 0
#endif
#ifndef BARNEY_WIDE_OCT
# define BARNEY_WIDE_OCT 0
#endif
/* up_m6 merge: neither experiment is ported onto the m6 traversal
   (LeanStack stack, w4d octant loads BARNEY_WIDE_OCTANT, which already
   does what WIDE_OCT does, with 256-bit ref loads and the tie zero) */
#if BARNEY_WIDE_WW || BARNEY_WIDE_OCT
# error "BARNEY_WIDE_WW / BARNEY_WIDE_OCT (round 25) are not available on the m6 traversal (see BARNEY_WIDE_OCTANT)"
#endif
/* where to prefetch (modes 1/2): at push time the nearest pushed child
   (or all, see NEAREST_ONLY); at pop time the entry left on top of the
   stack (the likely next pop after the popped node's subtree) */
#ifndef BARNEY_WIDE_PF_PUSH
# define BARNEY_WIDE_PF_PUSH 1
#endif
#ifndef BARNEY_WIDE_PF_POP
# define BARNEY_WIDE_PF_POP 0
#endif
/* diagnostic: attribute the node-load wait to the path that chose the
   node (descend / pop / BLAS root) by loading the next node at the end
   of each path and consuming it there (sink registers) */
#ifndef BARNEY_WIDE_STALLTAG
# define BARNEY_WIDE_STALLTAG 0
#endif
#if BARNEY_WIDE_STALLTAG
      static __device__ unsigned int g_stallTagSink;
#endif
#if BARNEY_WIDE_PREFETCH
      __device__ __forceinline__ void prefetchAddr(const void *p)
      {
# if BARNEY_WIDE_PREFETCH == 2
        asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
# else
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
# endif
      }
      __device__ __forceinline__
      void prefetchRef(const WideNode *nodes, const float4 *triV, uint32_t ref)
      {
        if (ref & WideNode4::LEAF) {
          const float4 *tp = triV + 3*(ref & ((1u << WideNode4::OFS_BITS)-1));
          prefetchAddr(tp); prefetchAddr(tp+2);
        } else {
          const char *np = (const char *)(nodes + ref);
#pragma unroll
          for (int s = 0; s < BARNEY_WIDE_PREFETCH_SECTORS; s++)
            prefetchAddr(np + 32*s);
        }
      }
#endif

      /*! BARNEY_PF2: short-distance prefetch at leaf entry (perf-out/pf).
          On GB200 prefetch.global.L1 (CCTL.E.PF1) does not allocate in L1
          (a later load sees L2 latency: 330 vs 67 cycles); only
          prefetch.global.L1::32B (SASS LDG.E.U8 RZ) fills L1, one 32-byte
          sector per instruction, so a whole 128-byte node is 4 of them.
          BARNEY_PF2_SITES bit 2 (only site kept): at leaf entry the stack
          top (read once there, shared with the leaf pop speculation,
          BARNEY_WIDE_LEAF_POPSPEC) is the next pop after the leaf's tests;
          prefetch it if it is in front of tmax.
          BARNEY_PF2_OP: 1 = L1::32B, 2 = prefetch.global.L2, 0 = none
          BARNEY_PF2_NSECT: sectors of an inner node (4 = whole node)
          BARNEY_PF2_LEAFTRI: triangles of a leaf target (0..2)
          BARNEY_PF2_MINNODE: inner nodes with a smaller index (upper
          levels, which stay in L1) are not prefetched
          BARNEY_PF2_TOPCACHE: the pop right after the leaf reuses the
          entry read at leaf entry also where POPSPEC is off (m7, m13)
          BARNEY_PF2_EARLY: prefetch before the leaf's triangle loads
          (2: and after the LEAFREST prefetches)
          BARNEY_PF2_LEAFREST: 2 = also prefetch every sector of the
          leaf's own triangles 2..min(cnt,LEAFREST_MAX)-1 (loaded by the
          later batches); 1 = triangles 2,3 only.
          Not in the cut kernel (m9: spills); LEAFREST not with a per-hit
          filter (m13: alpha +1%). */
#ifndef BARNEY_PF2_SITES
# define BARNEY_PF2_SITES 2
#endif
#ifndef BARNEY_PF2_OP
# define BARNEY_PF2_OP 1
#endif
#ifndef BARNEY_PF2_NSECT
# define BARNEY_PF2_NSECT 4
#endif
#ifndef BARNEY_PF2_LEAFTRI
# define BARNEY_PF2_LEAFTRI 2
#endif
#ifndef BARNEY_PF2_MINNODE
# define BARNEY_PF2_MINNODE 8192
#endif
#ifndef BARNEY_PF2_TOPCACHE
# define BARNEY_PF2_TOPCACHE 1
#endif
#ifndef BARNEY_PF2_EARLY
# define BARNEY_PF2_EARLY 1
#endif
#ifndef BARNEY_PF2_LEAFREST
# define BARNEY_PF2_LEAFREST 2
#endif
#ifndef BARNEY_PF2_LEAFREST_MAX
# define BARNEY_PF2_LEAFREST_MAX 16
#endif
/* 1: LEAFREST issued after the first batch's triangle loads (m3) */
#ifndef BARNEY_PF2_REST_LATE
# define BARNEY_PF2_REST_LATE 0
#endif
/* 0: no prefetch of the stack-top entry (LEAFREST / TOPCACHE only) */
#ifndef BARNEY_PF2_TOPPF
# define BARNEY_PF2_TOPPF 1
#endif
#if BARNEY_PF2_SITES
      __device__ __forceinline__ void pf2Addr(const void *p)
      {
# if BARNEY_PF2_OP == 1
        asm volatile("prefetch.global.L1::32B.valid_addr [%0];" :: "l"(p));
# elif BARNEY_PF2_OP == 2
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
# endif
      }
      /*! prefetch a stack entry's target: an inner node (NSECT sectors,
          skipped below MINNODE) or a leaf's first LEAFTRI triangles. A
          branch around it (warps where no lane prefetches skip it). */
      template<bool QN = false>
      __device__ __forceinline__
      void pf2Ref(const WideNode *nodes, const float4 *triV, uint32_t ref, bool go)
      {
        if (!go) return;
        if (!(ref & WideNode4::LEAF) && ref < BARNEY_PF2_MINNODE) return;
        if (ref & WideNode4::LEAF) {
# if BARNEY_PF2_LEAFTRI > 0
          const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
          const char *tp = (const char *)(triV + 3*(ref & ((1u << WideNode4::OFS_BITS)-1)));
          // every 32-byte sector of the first (one or two) 48-byte triangles
          const uint32_t nb = (BARNEY_PF2_LEAFTRI > 1 && cnt > 1) ? 96u : 48u;
          pf2Addr(tp); pf2Addr(tp+32);
          if (nb > 64) pf2Addr(tp+64);
          pf2Addr(tp+nb-1);
# endif
        } else if constexpr (QN) {
          // w4a: 64-byte quantized node = 2 sectors
          const char *np = (const char *)nodes + ((size_t)ref << 6);
          pf2Addr(np); pf2Addr(np + 32);
        } else {
          const char *np = (const char *)(nodes + ref);
#pragma unroll
          for (int s = 0; s < BARNEY_PF2_NSECT; s++)
            pf2Addr(np + 32*s);
        }
      }
#endif

      /*! w9d (port of w6a's BARNEY_W6A_EARLY onto m4): L1::32B prefetch
          of the child the traversal descends into, issued as soon as the
          box test has picked it (after the first 3 compare-swaps, before
          the rest of the sort and the pushes). Inner target: its 4
          sectors; leaf target: the sectors of its first 2 triangles.
          BARNEY_W9D_EARLY: 0 off, 1 inner + leaf, 2 inner only, 3 leaf only.
          BARNEY_W9D_KERN selects the traverseWide4 instantiations (bits:
          1 = m3 (128-B octant walk; m3q keeps w4a's PFDESC), 2 = per-hit
          filter m13, 4 = cut m9, 8 = binary+wide m7).
          w6a measured (on m3): in m13 (152 regs, ~10 warps/SM, latency
          bound) alpha -10%; in m3 (issue bound) it pays its own
          instructions. */
#ifndef BARNEY_W9D_EARLY
# define BARNEY_W9D_EARLY 1
#endif
#ifndef BARNEY_W9D_KERN
# define BARNEY_W9D_KERN 2
#endif
/* w9d: the same descend prefetch in the generic kernels' 4-wide BLAS
   walk (wideForEachPrim: m1/m5/m12 with BARNEY_WIDE_HOOK_ALL).
   BARNEY_W9D_WFE: 0 off, 1 inner targets, 2 also a leaf's first Prim;
   BARNEY_W9D_WFE_MODES: bit m = mode m (default m1, m5, m12) */
#ifndef BARNEY_W9D_WFE
# define BARNEY_W9D_WFE 1
#endif
/* w9d: 1 = at a leaf of wideForEachPrim, prefetch the stack top's node
   (the next pop) before the leaf's primitive tests */
#ifndef BARNEY_W9D_WFE_TOP
# define BARNEY_W9D_WFE_TOP 0
#endif
#ifndef BARNEY_W9D_WFE_MODES
# define BARNEY_W9D_WFE_MODES ((1<<1)|(1<<5)|(1<<12))
#endif
/* w9d: modes whose cuBQL binary walk prefetches (CUBQL_W9D_PF), bit m =
   mode m; default the generic filter kernel m4 */
#ifndef BARNEY_W9D_CUBQL
# define BARNEY_W9D_CUBQL (1<<4)
#endif
      __device__ __forceinline__ void w9dPfAddr(const void *p)
      { asm volatile("prefetch.global.L1::32B.valid_addr [%0];" :: "l"(p)); }
#if BARNEY_W9D_EARLY
      template<int MODE>
      __device__ __forceinline__
      void w9dPf(const WideNode *nodes, const float4 *triV, uint32_t ref)
      {
        if (ref & WideNode4::LEAF) {
          if (MODE == 2) return;
          const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
          const char *tp = (const char *)(triV + 3*(ref & ((1u << WideNode4::OFS_BITS)-1)));
          const uint32_t nb = cnt > 1 ? 96u : 48u;
          w9dPfAddr(tp); w9dPfAddr(tp+32);
          if (nb > 64) w9dPfAddr(tp+64);
          w9dPfAddr(tp+nb-1);
        } else {
          if (MODE == 3) return;
          const char *np = (const char *)(nodes + ref);
#pragma unroll
          for (int s = 0; s < 4; s++) w9dPfAddr(np + 32*s);
        }
      }
#endif

      /*! BARNEY_WIDE_SPEC: speculative shared-memory prefetch. After the
          pushes at an inner node, the nearest pushed sibling (rf[1], the
          next pop when the child we descend into is a leaf or a miss) is
          copied with __pipeline_memcpy_async (cuda_pipeline.h) into this
          thread's slot in shared memory (7 16-byte chunks, [chunk][thread],
          swizzle undone; or a leaf's first two triangles). A pop of that
          ref reads the slot instead of global memory. */
#ifndef BARNEY_WIDE_SPEC
# define BARNEY_WIDE_SPEC 0
#endif
#if BARNEY_WIDE_SPEC
#ifndef BARNEY_WIDE_SPEC_NOREAD
# define BARNEY_WIDE_SPEC_NOREAD 0
#endif
      // CUDA pipeline primitives (cuda_pipeline.h): __pipeline_memcpy_async
      // of 16 bytes = cp.async, __pipeline_commit = commit_group,
      // __pipeline_wait_prior(N) = wait_group N
      struct SpecPipe {};
      __device__ __forceinline__ void specCp16(SpecPipe &, void *dst, const void *src)
      {
#if BARNEY_WIDE_SPEC_SYNC
        *(uint4 *)dst = __ldg((const uint4 *)src); return;
#endif
        __pipeline_memcpy_async(dst,src,16);
      }
#endif

      /*! BARNEY_WIDE_OCTANT: per axis, load only the near-plane chunk
          (lo if rcp >= 0, else hi) and the far-plane chunk, selected
          once per ray by the sign of rcp; then tin = max(near planes, t0),
          tout = min(far planes, tmax) without the min/max ordering of
          each slab (-24 FMNMX per node). Bit-exact: for a fixed rcp the
          FMA is monotone in the box coordinate. Node layout unchanged:
          chunk c of node i sits at slot c ^ (i & 7), so near/far are
          per-ray XOR offsets (lo.x/hi.x = chunk 0/3, y 1/4, z 2/5).
          1: offsets in 3 per-ray registers; 2: re-derived from rcp's sign
          each visit; 3 (4): as 2 (1), plus refs and the zero pad chunk as
          one 256-bit load whose zero ties every FFMA to all node loads.
          1-4 measured slower than the min/max form in the trav track:
          with 1/2 ptxas sinks 3 of the 7 node loads below the first FFMAs
          (a second load round trip per visit); with 3/4 the loads were
          grouped but ptxas spilled the node pointer (+0.5% / +1.4%).
          w4d: on the m3 code (no spill any more) 3 is -0.8% / -0.5%, and
          5 (default; 3 with the refs copied into the pad chunk, see
          BARNEY_W4D_PADREF) -2.1% / -1.4% frame vs the min/max form. */
#ifndef BARNEY_WIDE_OCTANT
# define BARNEY_WIDE_OCTANT 5  // w4d: 5 (was 0)
#endif
#if BARNEY_WIDE_OCTANT && !BARNEY_WIDE_QUANT && BARNEY_WIDE_SWZ == 2 \
  && !BARNEY_WIDE_SPEC && !BARNEY_WIDE_STALLTAG
# define BN_WIDE_OCT BARNEY_WIDE_OCTANT
#else
# define BN_WIDE_OCT 0
#endif
      /*! w4d: BARNEY_WIDE_OCTANT 5 = 3, but the pad chunk holds a copy of
          the refs (BARNEY_W4D_PADREF, Group.cu): the 256-bit refs+pad load
          gives the refs directly (no OR of the two halves) and the tie
          zero is refs.x ^ pad.x (exact 0) */
#ifndef BARNEY_W4D_PADREF
# if BN_WIDE_OCT == 5
#  define BARNEY_W4D_PADREF 1
# else
#  define BARNEY_W4D_PADREF 0
# endif
#endif
/* w9a: BARNEY_W9A_OREG 1 = octant mode 5 with the near-plane chunk
   offsets in 3 per-ray registers (as modes 1/4) instead of re-deriving
   the masks (3 SHF + 3 LOP3 per visit) */
/* w9a: BARNEY_W9A_TIE3 1 = the octant-5 tie zero from 3 LOP3 (refs and
   5 of the 6 plane loads; fz untied) instead of 4 */
#ifndef BARNEY_W9A_TIE3
# define BARNEY_W9A_TIE3 0
#endif
#ifndef BARNEY_W9A_OREG
# define BARNEY_W9A_OREG 0
#endif
#define BN_OREG (BN_WIDE_OCT == 1 || BN_WIDE_OCT == 4 || (BN_WIDE_OCT == 5 && BARNEY_W9A_OREG))
#if BN_WIDE_OCT == 5 && !BARNEY_W4D_PADREF
# error "BARNEY_WIDE_OCTANT 5 needs BARNEY_W4D_PADREF"
#endif
/* w4d: 1 = inner-node visits read the stack top with the node loads (tied
   into the slab zero); a visit that hits no child pops it without an LDS
   round trip */
#ifndef BARNEY_W4D_IPOP
# define BARNEY_W4D_IPOP 0
#endif
/* w4a: m3 walks the 64-byte quantized node copy (WideNode4Q2, WideBVH.h).
   BARNEY_W4A_PFDESC: L1 prefetch of the descend target once the sort
   has fixed it (see traverseWide4); 1 (default): inner nodes only
   (125M -1.9%, 4.2M +-0.3%); 2: also leaves (4.2M +1.6%); 3: as 1, plus
   the second-nearest hit child (inner node) after the full sort */
#ifndef BARNEY_W4A_PFDESC
# define BARNEY_W4A_PFDESC 1
#endif
/* p4a: the quantized m3 path is independent of the 128-byte octant
   path (BN_WIDE_OCT, w4d): m3 walks the 64-byte nodes (near/far planes
   selected per node by the ray's sign), the other wide walks (m7, m9,
   m13) keep the octant 128-byte visit */
#if BARNEY_W4A_QNODE && !BARNEY_WIDE_QUANT && !BARNEY_WIDE_SPEC \
  && !BARNEY_WIDE_STALLTAG && BARNEY_WIDE_SWZ == 2
# define BN_QN 1
#else
# define BN_QN 0
#endif
#if BN_QN
      /*! 0x3F800000 (the decode's constant bytes) */
      static __constant__ uint32_t c_w4aK = 0x3F800000u;
#endif
/* p4a: BARNEY_P4A_HYBRID 1: Group.cu builds the quantized copy (and the
   preorder relayout) only for a triangle BLAS of at least BARNEY_P4A_QMIN
   wide nodes (env BN_P4A_QMIN), and m3 picks the walk per instance: the
   64-byte nodes pay off only where the tree is far beyond the caches
   (125M triangles: -4%), the octant 128-byte visit is cheaper in
   instructions (4.2M: QN +1.3%). 0: w4a as ported (every triangle BLAS
   quantized, m3 needs it) */
#ifndef BARNEY_P4A_HYBRID
# define BARNEY_P4A_HYBRID 2
#endif
/* p4a: with BN_QN, rf is declared before the QN / 128-byte branch;
   the 128-byte visits (octant or min/max) assign it */
#if BN_QN
# define BN_SET_RF(a,b,c,d) rf[0] = (a); rf[1] = (b); rf[2] = (c); rf[3] = (d)
#else
# define BN_SET_RF(a,b,c,d) uint32_t rf[4] = { (a), (b), (c), (d) }
#endif

      /*! w9a (BARNEY_W9A_SATSEL): the per-child miss select of the box
          test on the FMA pipe instead of the half-rate ALU pipe.
          dd = fma(sat(tin - tout), 2^127, tin): a hit (tin <= tout) gives
          sat(<= 0) = 0 and dd == tin exactly; a miss gives
          dd = tin + s*2^127 with s in (0,1]. A child is pushed /
          descended iff dd < 2^100 (not dd <= tmax: rays enter with tmax
          up to FLT_MAX, and an empty slot (dd >= 2^127) must never be
          descended); a miss passes only if tin - tout < 2^-27 (visited,
          then culled or tested: never a wrong miss), a hit only if
          tin < 2^100. FADD.SAT + FFMA (FMA pipe) replace FSETP + FSEL
          (ALU pipe). */
#ifndef BARNEY_W9A_SATSEL
# define BARNEY_W9A_SATSEL 1
#endif
/* w9a (BARNEY_W9A_T0SAT, needs SATSEL+NOTMAX): in m3/m3q (no cut, no
   filter: t0 == 0) the box test runs on t' = t*2^-64 (rcp scaled by an
   exact power of two: every slab value is the unscaled one times 2^-64,
   same rounding while t >= 2^-62), so the clamp tin = max(x0,y0,z0,0)
   is FFMA.SAT on x0 (clamp to [0,1]; a NaN x0 becomes 0, which FMNMX
   dropped in favour of t0 = 0 before) and tin = max3 (-1 FMNMX per
   child). Pushed distances are scaled: this walk's pops compare against
   tmax*2^-64; tcull' = min(tmax*2^-64, 0.5) (children beyond t = 2^63
   are dropped). With t0 > 0 the clamp at 0 would only be conservative,
   but the switch applies only where t0 is the literal 0 */
#ifndef BARNEY_W9A_T0SAT
# define BARNEY_W9A_T0SAT 0
#endif
#if BARNEY_W9A_SATSEL
      __device__ __forceinline__ float w9aSel(float tin, float tout)
      {
        float s;
        asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(s) : "f"(tin), "f"(tout));
        return fmaf(s,0x1p127f,tin);
      }
# define BN_DSEL(tin,tout) w9aSel(tin,tout)
/* w9a (BARNEY_W9A_NOTMAX, needs SATSEL): tout = min(x1,y1,z1) without
   tmax; a child is used iff dd <= tcull = min(tmax, 2^100) instead. Same
   decisions: tin <= tout and tin <= tmax iff tin <= min(tout,tmax)
   (-1 FMNMX per child) */
# ifndef BARNEY_W9A_NOTMAX
#  define BARNEY_W9A_NOTMAX 1
# endif
# if BARNEY_W9A_NOTMAX
#  define BN_TOUTMAX(z1) (z1)
#  define BN_DHIT(x) ((x) <= tcull)
# else
#  define BN_TOUTMAX(z1) fminf(z1,tmax)
#  define BN_DHIT(x) ((x) < 0x1p100f)
# endif
#else
# define BN_DSEL(tin,tout) (((tin) <= (tout)) ? (tin) : INF)
# define BN_DHIT(x) ((x) != INF)
# define BN_TOUTMAX(z1) fminf(z1,tmax)
#endif

/* w12b: BARNEY_W12B_F2 (sm_100 packed f32x2 FMA-pipe ops FFMA2 /
   FMUL2: two IEEE fp32 operations in one issue slot, results
   bit-identical to the scalar ones; a scalar operand is broadcast):
   bit 0 (1): the 24 slab-plane FFMAs of the 64-byte quantized node
   visit (m3q / m3rq / m16qq) as 12 FFMA2 (children 0,1 and 2,3
   paired; the PRMT decode writes the pair registers directly), the
   SATSEL select's FFMA paired (m3q / m3rq);
   bit 2 (4): the x/y setup of the QN visits (R = scale*rcp, o*rcp,
   C = origin*rcp - o*rcp) as FMUL2 / FFMA2;
   bit 3 (8): the 24 slab FFMAs of the 128-byte octant visit
   (traverseWide4 octant path: m3, m7, m9, m13; m3r) as 12 FFMA2 on
   the loaded plane chunks (aligned register quads: no moves).
   (bit 1, a paired triangle test, is not implemented: the soup keeps
   each triangle as 3 contiguous float4, so pairing two triangles'
   components needs a move per operand.)
   blobs 4.2M / 125M: -2.0% / -2.0% (m3rq -3.5%, m3q -3%, m16qq -6% at
   4.2M), instances -1.2% (bit 3). */
#ifndef BARNEY_W12B_F2
# define BARNEY_W12B_F2 13
#endif
/* w12b: PSORT 1 = the closest-hit visits of m3rq / m3r (both node
   formats) and m3q (QN) drop compare-swap (1,3) from the 5-swap sort:
   slot 0 (descend target) is exact, slot 1 (next pop) is the second
   nearest in 20 of 24 orders; misordered entries cost only visits
   (pops cull by distance, so any order is correct): -0.5% / -0.7% */
#ifndef BARNEY_W12B_PSORT
# define BARNEY_W12B_PSORT 1
#endif
#if BARNEY_W12B_F2 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
# undef BARNEY_W12B_F2
# define BARNEY_W12B_F2 0
#endif
#if BARNEY_W12B_F2
      __device__ __forceinline__ float2 w12bP(float a, float b) { return make_float2(a,b); }
      __device__ __forceinline__ float2 w12bB(float a) { return make_float2(a,a); }
      /*! w12b (bit 3): fma(a.c, r, c) for the 4 lanes of a loaded float4
          (128-byte octant visit: the plane chunk is an aligned register
          quad, so the pairs need no moves) */
      __device__ __forceinline__ float4 w12bF4(const float4 &a, float r, float c)
      {
        const float2 lo = __ffma2_rn(w12bP(a.x,a.y),w12bB(r),w12bB(c));
        const float2 hi = __ffma2_rn(w12bP(a.z,a.w),w12bB(r),w12bB(c));
        return make_float4(lo.x,lo.y,hi.x,hi.y);
      }
      /*! w12b: slab interval [tin,tout] of the 4 children of a quantized
          node from the near/far plane words (one byte per child), as the
          scalar QN visits compute it: t = F*R + C, F = 1 + q 2^-15,
          tin = max(max(x0,y0),max(z0,t0)), tout = min(min(x1,y1),Z(z1))
          (TM: Z(z1) = min(z1,tm), else z1) */
      template<bool TM>
      __device__ __forceinline__
      void w12bQSlab(uint32_t nX, uint32_t fX, uint32_t nY, uint32_t fY,
                     uint32_t nZ, uint32_t fZ, uint32_t K,
                     float Rx, float Ry, float Rz, float Cx, float Cy, float Cz,
                     float t0, float tm, float tin[4], float tout[4])
      {
        auto FQ = [K](uint32_t w, uint32_t sel)
        { return __uint_as_float(__byte_perm(w,K,sel)); };
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const uint32_t s0 = 0x7604u | ((uint32_t)(2*p) << 4);
          const uint32_t s1 = 0x7604u | ((uint32_t)(2*p+1) << 4);
          auto PL = [&](uint32_t w, float R, float C) {
            return __ffma2_rn(w12bP(FQ(w,s0),FQ(w,s1)),w12bB(R),w12bB(C)); };
          const float2 x0 = PL(nX,Rx,Cx), x1 = PL(fX,Rx,Cx);
          const float2 y0 = PL(nY,Ry,Cy), y1 = PL(fY,Ry,Cy);
          const float2 z0 = PL(nZ,Rz,Cz), z1 = PL(fZ,Rz,Cz);
          tin[2*p]    = fmaxf(fmaxf(x0.x,y0.x),fmaxf(z0.x,t0));
          tin[2*p+1]  = fmaxf(fmaxf(x0.y,y0.y),fmaxf(z0.y,t0));
          tout[2*p]   = fminf(fminf(x1.x,y1.x),TM ? fminf(z1.x,tm) : z1.x);
          tout[2*p+1] = fminf(fminf(x1.y,y1.y),TM ? fminf(z1.y,tm) : z1.y);
        }
      }
# if BARNEY_W9A_SATSEL
      /*! w12b: w12bQSlab<false> + BN_DSEL (SATSEL, NOTMAX), pair by pair
          (MODE 1: select FFMA paired, 0: scalar) */
      template<int MODE>
      __device__ __forceinline__
      void w12bQDD(uint32_t nX, uint32_t fX, uint32_t nY, uint32_t fY,
                   uint32_t nZ, uint32_t fZ, uint32_t K,
                   float Rx, float Ry, float Rz, float Cx, float Cy, float Cz,
                   float t0, float dd[4])
      {
        auto FQ = [K](uint32_t w, uint32_t sel)
        { return __uint_as_float(__byte_perm(w,K,sel)); };
#pragma unroll
        for (int p = 0; p < 2; p++) {
          const uint32_t s0 = 0x7604u | ((uint32_t)(2*p) << 4);
          const uint32_t s1 = 0x7604u | ((uint32_t)(2*p+1) << 4);
          auto PL = [&](uint32_t w, float R, float C) {
            return __ffma2_rn(w12bP(FQ(w,s0),FQ(w,s1)),w12bB(R),w12bB(C)); };
          const float2 x0 = PL(nX,Rx,Cx), x1 = PL(fX,Rx,Cx);
          const float2 y0 = PL(nY,Ry,Cy), y1 = PL(fY,Ry,Cy);
          const float2 z0 = PL(nZ,Rz,Cz), z1 = PL(fZ,Rz,Cz);
          const float ia = fmaxf(fmaxf(x0.x,y0.x),fmaxf(z0.x,t0));
          const float ib = fmaxf(fmaxf(x0.y,y0.y),fmaxf(z0.y,t0));
          const float oa = fminf(fminf(x1.x,y1.x),z1.x);
          const float ob = fminf(fminf(x1.y,y1.y),z1.y);
          if (MODE == 1) {
            float sa, sb;
            asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(sa) : "f"(ia), "f"(oa));
            asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(sb) : "f"(ib), "f"(ob));
            const float2 r = __ffma2_rn(w12bP(sa,sb),w12bB(0x1p127f),w12bP(ia,ib));
            dd[2*p] = r.x; dd[2*p+1] = r.y;
          } else {
            dd[2*p] = w9aSel(ia,oa); dd[2*p+1] = w9aSel(ib,ob);
          }
        }
      }
# endif
#endif

      /*! traversal stack entry: x = node index (or leaf ref), y = entry
          distance (float bits). One 8-byte shared-memory access per
          push/pop; a thread's entries are BLOCK apart (no bank conflicts) */
      using StackEntry = uint2;

      /*! lean stack: the stack pointer is a 32-bit byte position
          spA = tid*8 + sp*ROW in the shared stack s_ent (entries of a
          thread ROW bytes apart). A push or pop is one STS/LDS with an
          immediate offset, and every bound is a compare against a
          constant (exact: tid*8 < ROW): sp >= SMEM_DEPTH iff
          spA >= S_END = SMEM_DEPTH*ROW, local overflow index
          (spA - S_END) / ROW. Before, ptxas rematerialized the generic
          s_my pointer (S2R TID.X, S2UR CgaCtaId, UMOV, UIADD3, ULEA,
          LEA, LEA) on every push and pop.
          BARNEY_TRI_LEAN_STACK 3 (default): spA is the absolute shared
          address (asm ld/st.shared) and S_END the immediate
          BARNEY_TRI_SMEM_OFS + SMEM_DEPTH*ROW: shared addresses carry the
          CTA id in bits 24+, which is 0 (the kernel is never launched as
          a cluster), and s_ent is the kernel's only static shared
          variable, so it sits at BARNEY_TRI_SMEM_OFS (after the 1 KB
          reserved per CTA); checked at entry (trap if not). No S2R and no
          register for the bounds (-2% frame). 1: portable, spA relative
          to s_ent with C++ accesses; ptxas still rematerializes s_ent's
          address (S2R SR_CgaCtaId + LEA) per push/pop (neutral). Keeping
          S_END in a register instead made ptxas spill the node pointer
          (+1..3%). */
#ifndef BARNEY_TRI_LEAN_STACK
# define BARNEY_TRI_LEAN_STACK 3
#endif
      enum : uint32_t { ROW = BLOCK*(uint32_t)sizeof(StackEntry) };
      static_assert((ROW & (ROW-1)) == 0, "BLOCK must be a power of two");
#ifndef BARNEY_TRI_SMEM_OFS
# define BARNEY_TRI_SMEM_OFS 0x400
#endif
#if BARNEY_TRI_LEAN_STACK == 3
      struct LeanStack {
        __device__ __forceinline__ uint32_t sEnd() const
        { return BARNEY_TRI_SMEM_OFS + SMEM_DEPTH*ROW; }
        __device__ __forceinline__ void st(uint32_t a, uint32_t x, uint32_t y) const
        { asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(a), "r"(x), "r"(y)); }
        __device__ __forceinline__ StackEntry ld(uint32_t a) const
        {
          StackEntry e;
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(e.x), "=r"(e.y) : "r"(a));
          return e;
        }
      };
#else
      struct LeanStack {
        char *base;     // s_ent
        __device__ __forceinline__ uint32_t sEnd() const { return SMEM_DEPTH*ROW; }
        __device__ __forceinline__ void st(uint32_t a, uint32_t x, uint32_t y) const
        { *(StackEntry *)(base + a) = make_uint2(x,y); }
        __device__ __forceinline__ StackEntry ld(uint32_t a) const
        { return *(const StackEntry *)(base + a); }
      };
#endif
      __device__ __forceinline__ uint32_t localIdx(uint32_t spA, uint32_t S_END)
      { return (spA - S_END) / ROW; }

      /*! inline cut-plane test (modes 9/12): same as
          OptixGlobals::hitOnInvisibleSide */
      struct CutTest {
        vec3f org, dir; vec4f cp;
        __device__ __forceinline__ bool rejects(float t) const
        {
          if (cp.w <= -1e28f) return false;
          const vec3f P = org + t * dir;
          return dot(vec3f(cp.x,cp.y,cp.z),P) + cp.w < 0.f;
        }
      };

      /*! w9a (BARNEY_W9A_CSWAPMM): the distances of a compare-swap as
          FMNMX min/max (independent of the predicate: the next level of
          the network does not wait for FSETP -> FSEL); the refs follow
          the predicate. Same pairs (dd is never NaN; ties keep the order,
          min/max of equal values are equal up to the sign of zero) */
#ifndef BARNEY_W9A_CSWAPMM
# define BARNEY_W9A_CSWAPMM 0
#endif
      __device__ __forceinline__ void cswap(float &da, uint32_t &ra,
                                            float &db, uint32_t &rb)
      {
        const bool s = db < da;
#if BARNEY_W9A_CSWAPMM
        const float lo = fminf(da,db), hi = fmaxf(da,db);
        da = lo; db = hi;
#else
        const float    td = s ? db : da; db = s ? da : db; da = td;
#endif
        const uint32_t tr = s ? rb : ra; rb = s ? ra : rb; ra = tr;
      }

      /*! traverse one BLAS as a 4-wide BVH, from its root; the stack
          starts at 'spBase' (entries below belong to the TLAS). Returns
          true iff an occlusion-only ray found its hit. */
      /*! per-candidate hook: true = accept (modes 3/9: always) */
      struct NoFilter {
        __device__ __forceinline__
        bool operator()(int, uint32_t, float, float, float) const { return true; }
        /*! w8: with the soup's prim record (geomID, primID) */
        __device__ __forceinline__
        bool operator()(int, uint32_t, float, float, float, int, int) const { return true; }
      };

      /*! walk one BLAS as a 4-wide BVH from its root; the stack starts
          at 'spBase' (entries below belong to the TLAS). Returns true iff
          an occlusion-only ray found its hit. spBase: shared address of
          this thread's next free entry (lean stack, see LeanStack; entries
          ROW bytes apart); deeper entries
          overflow to l_ent. tmax must be finite (empty child slots hold
          an all-+inf box, see k_collapseLevel). One loop body on purpose:
          factoring the step into a function made ptxas spill the node
          pointer again (local loads 8M -> 33M sectors, +2.5% frame). */
      /*! BATCH: batched leaf loads (BARNEY_WIDE_LEAF_BATCH); only the
          wide-only kernel (m3) uses them: in m7 (binary + wide paths) and
          m13 (per-hit filter) the extra registers cost more than they save */
      template<bool CUT, typename F, bool BATCH = true, bool QNT = true>
      __device__ __forceinline__
      bool traverseWide4(const CutTest &cut, const F &accept,
                         const WideNode *nodes, const float4 *triV,
                         const vec3f &o, const vec3f &d, float t0,
                         float &tmax, int &bestPrim,
                         int instID, vec2f &bary, bool terminateOnHit,
                         uint32_t spBase, const LeanStack stk, StackEntry *l_ent)
      {
        // w9a: T0Z (BARNEY_W9A_T0SAT): box test on t*2^-64 with the t0 = 0
        // clamp as FFMA.SAT
        constexpr bool T0Z = BARNEY_W9A_T0SAT && BARNEY_W9A_SATSEL && BARNEY_W9A_NOTMAX
          && BN_WIDE_OCT != 0 && !CUT && BATCH && std::is_same<F,NoFilter>::value;
        constexpr float SC = T0Z ? 0x1p-64f : 1.f;
        const vec3f rcp = T0Z
          ? vec3f(SC*(1.f/d.x),SC*(1.f/d.y),SC*(1.f/d.z))
          : vec3f(1.f/d.x,1.f/d.y,1.f/d.z);
        const vec3f ood = o * rcp;
        const float INF = __int_as_float(0x7f800000);
        // w4a: m3 (no cut, no filter, batched leaves) walks 'nodes' as the
        // 64-byte quantized copy (WideNode4Q2)
        constexpr bool QN = BN_QN && QNT && !CUT && BATCH && std::is_same<F,NoFilter>::value;
        // spA: position of the next free entry (see LeanStack)
        uint32_t spA = spBase;
#if BARNEY_WIDE_TERM_BIT
        // terminateOnHit rides in bit 0 of the (8-byte aligned) stack base:
        // as a separate flag ptxas spilled it and reloaded it (LDL) after
        // every leaf
        const uint32_t spB = spBase | (terminateOnHit ? 1u : 0u);
# define BN_STK_AT_BASE(a) (((a) ^ spB) <= 1u)
# define BN_TERM_HIT() ((spB & 1u) && bestPrim >= 0)
#else
# define BN_STK_AT_BASE(a) ((a) == spBase)
# define BN_TERM_HIT() (terminateOnHit && bestPrim >= 0)
#endif
        const uint32_t S_END = stk.sEnd();
#if BN_OREG
        // byte offsets of the near-plane chunks (far = near ^ 0x30/0x50/0x70)
        const uint32_t oX = (__float_as_uint(rcp.x) >> 31) ? 0x30u : 0x00u;
        const uint32_t oY = (__float_as_uint(rcp.y) >> 31) ? 0x40u : 0x10u;
        const uint32_t oZ = (__float_as_uint(rcp.z) >> 31) ? 0x50u : 0x20u;
#endif
        // a push at spA stays in shared memory iff spA < S_END
        auto pushEnt = [&](uint32_t x, uint32_t y) -> bool {
          if (spA < S_END) stk.st(spA,x,y);
          else if (spA < S_END + LOCAL_DEPTH*ROW)
            l_ent[localIdx(spA,S_END)] = make_uint2(x,y);
          else return false; // overflow (cannot happen for sane trees)
          spA += ROW;
          return true;
        };
        uint32_t ref = 0;
        BN_PATH(0xffffffffu);
        BN_PATH((uint32_t)(((uintptr_t)nodes >> 7) & 0x0fffffffu));
#if BARNEY_WIDE_LEAF_PAIR
        uint32_t ref2 = 0;              // second leaf of a pair (0 = none)
        float    dist2 = 0.f;
#endif
#if BARNEY_WIDE_STALLTAG
        auto fold = [](const WideChildren &w) -> uint32_t {
          return __float_as_uint(w.lx.x) ^ __float_as_uint(w.ly.x) ^ __float_as_uint(w.lz.x)
            ^ __float_as_uint(w.hx.x) ^ __float_as_uint(w.hy.x) ^ __float_as_uint(w.hz.x) ^ w.rr.x;
        };
        uint32_t sinkD = 0, sinkP = 0, sinkR = 0;
        WideChildren wcN = loadWide(nodes,0);
        sinkR = fold(wcN) * 3u;           // root: wait here
# define BN_SINK_OUT() \
        if ((sinkD ^ sinkP ^ sinkR) == 0x9e3779b9u) g_stallTagSink = sinkD + sinkP + sinkR
#else
# define BN_SINK_OUT()
#endif
#if BARNEY_WIDE_SPEC
        // two slots used alternately: a slot's previous copy is the
        // older of the (at most) two pending groups
        __shared__ uint4 s_pf[2][7][BLOCK];
        SpecPipe pipe;
        uint4 *const pf0 = &s_pf[0][0][threadIdx.x];
        uint4 *pf = pf0;                // slot read by the current item
        uint32_t pfRef0 = 0xffffffffu, pfRef1 = 0xffffffffu;
        int  pfNext = 0;                // slot the next copy goes to
        bool pfHit = false;             // 'ref' was popped from a slot
        auto specIssue = [&](uint32_t r) {
          uint4 *const pf = pf0 + pfNext*7*BLOCK;
          __pipeline_wait_prior(1);     // this slot's previous copy
          if (!(r & WideNode4::LEAF)) {
            const uintptr_t base = (uintptr_t)(nodes + r);
            const uint32_t  sw   = (r & 7u) << 4;
#pragma unroll
            for (int c = 0; c < 7; c++)
              specCp16(pipe,pf + c*BLOCK,(const void *)(base | (sw ^ (c << 4))));
          } else {
            const uint32_t cnt = (r & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
            const uint4 *src = (const uint4 *)(triV + 3*(r & ((1u << WideNode4::OFS_BITS)-1)));
            specCp16(pipe,pf+0*BLOCK,src+0); specCp16(pipe,pf+1*BLOCK,src+1); specCp16(pipe,pf+2*BLOCK,src+2);
            if (cnt > 1) {
              specCp16(pipe,pf+3*BLOCK,src+3); specCp16(pipe,pf+4*BLOCK,src+4); specCp16(pipe,pf+5*BLOCK,src+5);
            }
          }
          __pipeline_commit();
          if (pfNext) pfRef1 = r; else pfRef0 = r;
          pfNext ^= 1;
        };
#endif
        while (true) {
          if (!(ref & WideNode4::LEAF)) {
            BN_TRAV_STAT(1);
            BN_PATH(ref);
            float dd[4];
#if BARNEY_W9A_SATSEL && BARNEY_W9A_NOTMAX
            const float tcull = fminf(tmax*SC,T0Z ? 0.5f : 0x1p100f);
#endif
#if BN_QN
            uint32_t rf[4];
            if constexpr (QN) {
              const uintptr_t nb = (uintptr_t)nodes + ((uintptr_t)ref << 6);
# if BARNEY_W4A_Q256
              float4 a0, a1, b0, b1;
#  if BARNEY_W4A_Q256 == 2
              ldg256((const float *)nb,a0,a1);
              ldg256((const float *)(nb + 32),b0,b1);
#  else
              // 2 x 32-byte halves, swapped by bit 1 of ref (wideQSlot16)
              const uint32_t  sw = (ref & 2u) << 4;
              ldg256((const float *)(nb | sw),a0,a1);
              ldg256((const float *)(nb | (sw ^ 32u)),b0,b1);
#  endif
              auto U4 = [](const float4 &v) {
                return make_uint4(__float_as_uint(v.x),__float_as_uint(v.y),
                                  __float_as_uint(v.z),__float_as_uint(v.w)); };
              const uint4 Q0 = U4(a0), Q1 = U4(a1), Q2 = U4(b0), Q3 = U4(b1);
# else
              // 4 x 16-byte chunks, chunk c at slot c ^ (ref & 3)
              const uint32_t  sw = (ref & 3u) << 4;
              auto atq = [nb,sw](uint32_t c) { return (const uint4 *)(nb | (sw ^ (c << 4))); };
              const uint4 Q0 = __ldg(atq(0)), Q1 = __ldg(atq(1));
              const uint4 Q2 = __ldg(atq(2)), Q3 = __ldg(atq(3));
# endif
              rf[0] = Q0.x; rf[1] = Q0.y; rf[2] = Q1.x; rf[3] = Q1.y;
              // t = F*R + C, F = 1 + q*2^-15, R = 2^(e+15)*rcp (exact)
# if BARNEY_W4A_QOFS && (BARNEY_W12B_F2 & 4)
              // w12b: x/y setup as FMUL2 / FFMA2 (same roundings)
              const float2 rxy = w12bP(rcp.x,rcp.y);
              const float2 Rxy = __fmul2_rn(w12bP(__uint_as_float(Q2.z),__uint_as_float(Q2.w)),rxy);
              const float2 Cxy = __ffma2_rn(w12bP(__uint_as_float(Q3.x),__uint_as_float(Q3.y)),rxy,
                                            w12bP(-ood.x,-ood.y));
              const float Rx = Rxy.x, Ry = Rxy.y, Cx = Cxy.x, Cy = Cxy.y;
              const float Rz = __uint_as_float(Q3.w)*rcp.z;
              const float Cz = fmaf(__uint_as_float(Q3.z),rcp.z,-ood.z);
# else
              const float Rx = __uint_as_float(Q2.z)*rcp.x;
              const float Ry = __uint_as_float(Q2.w)*rcp.y;
              const float Rz = __uint_as_float(Q3.w)*rcp.z;
# endif
# if BARNEY_W4A_QOFS
#  if !(BARNEY_W12B_F2 & 4)
              // c3 holds origin - scale
              const float Cx = fmaf(__uint_as_float(Q3.x),rcp.x,-ood.x);
              const float Cy = fmaf(__uint_as_float(Q3.y),rcp.y,-ood.y);
              const float Cz = fmaf(__uint_as_float(Q3.z),rcp.z,-ood.z);
#  endif
# else
              const float Cx = fmaf(__uint_as_float(Q3.x),rcp.x,-ood.x) - Rx;
              const float Cy = fmaf(__uint_as_float(Q3.y),rcp.y,-ood.y) - Ry;
              const float Cz = fmaf(__uint_as_float(Q3.z),rcp.z,-ood.z) - Rz;
# endif
              // near plane = lo for rcp >= 0, hi for rcp < 0
              const bool sx = rcp.x < 0.f, sy = rcp.y < 0.f, sz = rcp.z < 0.f;
              const uint32_t nX = sx ? Q0.w : Q0.z, fX = sx ? Q0.z : Q0.w;
              const uint32_t nY = sy ? Q1.w : Q1.z, fY = sy ? Q1.z : Q1.w;
              const uint32_t nZ = sz ? Q2.y : Q2.x, fZ = sz ? Q2.x : Q2.y;
              // the constant bytes 3F 80 00 come from a register (c_w4aK,
              // unknown to ptxas): with an immediate ptxas put the constant
              // in PRMT's immediate slot and built each selector in a
              // register (+24 IMAD per node)
              const uint32_t K = *(const volatile uint32_t *)&c_w4aK;
#if (BARNEY_W12B_F2 & 1) && BARNEY_W9A_SATSEL && BARNEY_W9A_NOTMAX
              if constexpr (!T0Z) {
                // w12b: 12 FFMA2 for the 24 planes (m3q)
                w12bQDD<1>(nX,fX,nY,fY,nZ,fZ,K,Rx,Ry,Rz,Cx,Cy,Cz,t0,dd);
              } else
#endif
              {
              auto FQ = [K](uint32_t w, uint32_t sel)
              { return __uint_as_float(__byte_perm(w,K,sel)); };
#pragma unroll
              for (int k = 0; k < 4; k++) {
                const uint32_t sel = 0x7604u | ((uint32_t)k << 4);
                const float x0r = fmaf(FQ(nX,sel),Rx,Cx), x1 = fmaf(FQ(fX,sel),Rx,Cx);
                const float y0 = fmaf(FQ(nY,sel),Ry,Cy), y1 = fmaf(FQ(fY,sel),Ry,Cy);
                const float z0 = fmaf(FQ(nZ,sel),Rz,Cz), z1 = fmaf(FQ(fZ,sel),Rz,Cz);
                const float x0 = T0Z ? __saturatef(x0r) : x0r;
                const float tin  = T0Z ? fmaxf(fmaxf(x0,y0),z0) : fmaxf(fmaxf(x0,y0),fmaxf(z0,t0));
                const float tout = fminf(fminf(x1,y1),BN_TOUTMAX(z1));
                dd[k] = BN_DSEL(tin,tout);
              }
              }
            } else {
#endif
            #if BARNEY_WIDE_QUANT
            // quantized node: t = q * (2^e * rcp) + (origin - o) * rcp
            const uint4 *np = (const uint4 *)(nodes + ref);
            const uint4 H = __ldg(np+0), R = __ldg(np+1);
            const uint4 Q0 = __ldg(np+2), Q1 = __ldg(np+3);
            uint32_t rf[4] = { R.x, R.y, R.z, R.w };
            auto p2 = [](uint32_t e8) {
              return __int_as_float(((int)(int8_t)e8 + 127) << 23); };
            const vec3f rs(p2(H.w & 0xff)*rcp.x, p2((H.w >> 8) & 0xff)*rcp.y,
                         p2((H.w >> 16) & 0xff)*rcp.z);
            const vec3f bs((__uint_as_float(H.x)-o.x)*rcp.x,
                         (__uint_as_float(H.y)-o.y)*rcp.y,
                         (__uint_as_float(H.z)-o.z)*rcp.z);
#pragma unroll
            for (int k = 0; k < 4; k++) {
              auto B = [k](uint32_t v) { return (float)((v >> (8*k)) & 0xff); };
              const float x0 = fmaf(B(Q0.x),rs.x,bs.x), x1 = fmaf(B(Q0.w),rs.x,bs.x);
              const float y0 = fmaf(B(Q0.y),rs.y,bs.y), y1 = fmaf(B(Q1.x),rs.y,bs.y);
              const float z0 = fmaf(B(Q0.z),rs.z,bs.z), z1 = fmaf(B(Q1.y),rs.z,bs.z);
#else
#if BARNEY_WIDE_SPEC
            WideChildren wc;
            if (pfHit) {
              wc.lx = *(const float4 *)(pf+0*BLOCK); wc.ly = *(const float4 *)(pf+1*BLOCK);
              wc.lz = *(const float4 *)(pf+2*BLOCK); wc.hx = *(const float4 *)(pf+3*BLOCK);
              wc.hy = *(const float4 *)(pf+4*BLOCK); wc.hz = *(const float4 *)(pf+5*BLOCK);
              wc.rr = pf[6*BLOCK];
#if BARNEY_WIDE_SPEC_DEBUG
              {
                const WideChildren g = loadWide(nodes,ref);
                const uint32_t *a = (const uint32_t *)&wc, *b = (const uint32_t *)&g;
                for (int w = 0; w < 28; w++) if (a[w] != b[w]) {
                  printf("SPECDBG node ref %u word %d %x/%x\n",ref,w,a[w],b[w]); __trap(); }
              }
#endif
            } else
              wc = loadWide(nodes,ref);
#elif BARNEY_WIDE_STALLTAG
            const WideChildren wc = wcN;
#elif BN_WIDE_OCT
            // node base with the swizzle folded in (base is 128-B aligned)
            const uintptr_t nb = (uintptr_t)(nodes + ref) | ((ref & 7u) << 4);
#if BARNEY_W4D_IPOP && BN_WIDE_OCT == 5
            const bool ipOk = !BN_STK_AT_BASE(spA) && spA - ROW < S_END;
            StackEntry ipe = make_uint2(0u,0u);
            if (ipOk) ipe = stk.ld(spA - ROW);
#endif
            auto at = [nb](uint32_t off) { return (const float4 *)(nb ^ off); };
# if BN_OREG
            const float4 nx = __ldg(at(oX)), fx = __ldg(at(oX ^ 0x30u));
            const float4 ny = __ldg(at(oY)), fy = __ldg(at(oY ^ 0x50u));
            const float4 nz = __ldg(at(oZ)), fz = __ldg(at(oZ ^ 0x70u));
# else
            // octant masks re-derived from the sign of rcp at every visit
            // (asm volatile: not hoisted into 3 loop-carried registers)
            // near x = chunk 0 ^ (m & 3), y = 1 ^ (m & 5), z = 2 ^ (m & 7)
            uint32_t mx, my, mz;
            asm volatile("shr.s32 %0, %1, 31;" : "=r"(mx) : "r"(__float_as_uint(rcp.x)));
            asm volatile("shr.s32 %0, %1, 31;" : "=r"(my) : "r"(__float_as_uint(rcp.y)));
            asm volatile("shr.s32 %0, %1, 31;" : "=r"(mz) : "r"(__float_as_uint(rcp.z)));
            const float4 nx = __ldg(at(mx & 0x30u)), fx = __ldg(at(~mx & 0x30u));
            const float4 ny = __ldg(at(0x10u ^ (my & 0x50u))), fy = __ldg(at(0x10u ^ (~my & 0x50u)));
            const float4 nz = __ldg(at(0x20u ^ (mz & 0x70u))), fz = __ldg(at(0x20u ^ (~mz & 0x70u)));
# endif
# if BN_WIDE_OCT >= 3
            // refs (chunk 6) and pad (chunk 7, all 0) are one 32-B aligned
            // slot pair: one 256-bit load; the pad half is 0, so ref = a | b.
            // The zero z = pad & (one word of every plane load) is added to
            // -o*rcp: each FFMA depends on all loads, so ptxas cannot sink
            // part of them below the first FFMAs (it did: a second load
            // round trip per visit). Exact: fma(-o,rcp,+0) = -(o*rcp).
            float4 qa, qb;
            ldg256((const float *)(((uintptr_t)(nodes + ref))
                                   | (~((ref & 7u) << 4) & 0x60u)),qa,qb);
#  if BN_WIDE_OCT == 5
            // pad = copy of the refs: either half is the refs, a ^ b = 0
            BN_SET_RF(__float_as_uint(qa.x), __float_as_uint(qa.y),
                      __float_as_uint(qa.z), __float_as_uint(qa.w));
#   if BARNEY_W4D_IPOP
            const uint32_t zb = (__float_as_uint(qa.x) ^ __float_as_uint(qb.x))
              & (__float_as_uint(nx.x) | __float_as_uint(fx.x) | __float_as_uint(ny.x))
              & (__float_as_uint(fy.x) | __float_as_uint(nz.x) | __float_as_uint(fz.x))
              & ipe.y;
#   elif BARNEY_W9A_TIE3
            // w9a: 3 LOP3 (fz untied): ((nx|fx|ny)|fy|nz) & (qa ^ qb)
            const uint32_t zb = (__float_as_uint(qa.x) ^ __float_as_uint(qb.x))
              & (__float_as_uint(nx.x) | __float_as_uint(fx.x) | __float_as_uint(ny.x)
                 | __float_as_uint(fy.x) | __float_as_uint(nz.x));
#   else
            const uint32_t zb = (__float_as_uint(qa.x) ^ __float_as_uint(qb.x))
              & (__float_as_uint(nx.x) | __float_as_uint(fx.x) | __float_as_uint(ny.x))
              & (__float_as_uint(fy.x) | __float_as_uint(nz.x) | __float_as_uint(fz.x));
#   endif
#  else
            BN_SET_RF(__float_as_uint(qa.x) | __float_as_uint(qb.x),
                      __float_as_uint(qa.y) | __float_as_uint(qb.y),
                      __float_as_uint(qa.z) | __float_as_uint(qb.z),
                      __float_as_uint(qa.w) | __float_as_uint(qb.w));
            const uint32_t zb = (__float_as_uint(qa.x) & __float_as_uint(qb.x))
              & (__float_as_uint(nx.x) | __float_as_uint(fx.x) | __float_as_uint(ny.x))
              & (__float_as_uint(fy.x) | __float_as_uint(nz.x) | __float_as_uint(fz.x));
#  endif
            const float zw = __uint_as_float(zb);
            const vec3f nood(fmaf(-o.x,rcp.x,zw),fmaf(-o.y,rcp.y,zw),fmaf(-o.z,rcp.z,zw));
# else
            const uint4  rr = __ldg((const uint4 *)at(0x60u));
            BN_SET_RF(rr.x, rr.y, rr.z, rr.w);
            const vec3f nood = -ood;
# endif
#if BARNEY_W12B_F2 & 8
            // w12b: the 24 slab FFMAs as 12 FFMA2 on the loaded chunks
            const float4 tnx = w12bF4(nx,rcp.x,nood.x), tfx = w12bF4(fx,rcp.x,nood.x);
            const float4 tny = w12bF4(ny,rcp.y,nood.y), tfy = w12bF4(fy,rcp.y,nood.y);
            const float4 tnz = w12bF4(nz,rcp.z,nood.z), tfz = w12bF4(fz,rcp.z,nood.z);
            const float NX[4] = {tnx.x,tnx.y,tnx.z,tnx.w}, FX[4] = {tfx.x,tfx.y,tfx.z,tfx.w};
            const float NY[4] = {tny.x,tny.y,tny.z,tny.w}, FY[4] = {tfy.x,tfy.y,tfy.z,tfy.w};
            const float NZ[4] = {tnz.x,tnz.y,tnz.z,tnz.w}, FZ[4] = {tfz.x,tfz.y,tfz.z,tfz.w};
# define W12B_SL(P,r,c) (P)
#else
            const float NX[4] = {nx.x,nx.y,nx.z,nx.w}, FX[4] = {fx.x,fx.y,fx.z,fx.w};
            const float NY[4] = {ny.x,ny.y,ny.z,ny.w}, FY[4] = {fy.x,fy.y,fy.z,fy.w};
            const float NZ[4] = {nz.x,nz.y,nz.z,nz.w}, FZ[4] = {fz.x,fz.y,fz.z,fz.w};
# define W12B_SL(P,r,c) fmaf(P,r,c)
#endif
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const float x0r = W12B_SL(NX[k],rcp.x,nood.x), x1 = W12B_SL(FX[k],rcp.x,nood.x);
              const float y0 = W12B_SL(NY[k],rcp.y,nood.y), y1 = W12B_SL(FY[k],rcp.y,nood.y);
              const float z0 = W12B_SL(NZ[k],rcp.z,nood.z), z1 = W12B_SL(FZ[k],rcp.z,nood.z);
#undef W12B_SL
              const float x0 = T0Z ? __saturatef(x0r) : x0r;
              const float tin  = T0Z ? fmaxf(fmaxf(x0,y0),z0) : fmaxf(fmaxf(x0,y0),fmaxf(z0,t0));
              const float tout = fminf(fminf(x1,y1),BN_TOUTMAX(z1));
#elif BARNEY_WIDE_SWZ == 1 && BARNEY_W2C_TIE
            WideChildren wc; float zw;
            loadWideTie(nodes,ref,wc,zw);
            const vec3f nood(fmaf(-o.x,rcp.x,zw),fmaf(-o.y,rcp.y,zw),
                             fmaf(-o.z,rcp.z,zw));
#else
            const WideChildren wc = loadWide(nodes,ref);
#endif
#if !BN_WIDE_OCT
#if !(BARNEY_WIDE_SWZ == 1 && BARNEY_W2C_TIE) || BARNEY_WIDE_SPEC || BARNEY_WIDE_STALLTAG
            const vec3f nood = -ood;
#endif
            const float4 lx = wc.lx, ly = wc.ly, lz = wc.lz;
            const float4 hx = wc.hx, hy = wc.hy, hz = wc.hz;
            const uint4  rr = wc.rr;
            BN_SET_RF(rr.x, rr.y, rr.z, rr.w);
            const float LX[4] = {lx.x,lx.y,lx.z,lx.w}, LY[4] = {ly.x,ly.y,ly.z,ly.w};
            const float LZ[4] = {lz.x,lz.y,lz.z,lz.w}, HX[4] = {hx.x,hx.y,hx.z,hx.w};
            const float HY[4] = {hy.x,hy.y,hy.z,hy.w}, HZ[4] = {hz.x,hz.y,hz.z,hz.w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const float x0 = fmaf(LX[k],rcp.x,nood.x), x1 = fmaf(HX[k],rcp.x,nood.x);
              const float y0 = fmaf(LY[k],rcp.y,nood.y), y1 = fmaf(HY[k],rcp.y,nood.y);
              const float z0 = fmaf(LZ[k],rcp.z,nood.z), z1 = fmaf(HZ[k],rcp.z,nood.z);
#endif // !BN_WIDE_OCT
#endif // BARNEY_WIDE_QUANT
#if !BN_WIDE_OCT
              const float tin
                = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),t0));
              const float tout
                = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),tmax));
#endif // !BN_WIDE_OCT
#if BARNEY_WIDE_QUANT
              dd[k] = (tin <= tout && rf[k] != WideNode4::EMPTY) ? tin : INF;
#else
              dd[k] = BN_DSEL(tin,tout);
#endif
            }
#if BN_QN
            } // !QN
#endif
            cswap(dd[0],rf[0],dd[1],rf[1]);
            cswap(dd[2],rf[2],dd[3],rf[3]);
            cswap(dd[0],rf[0],dd[2],rf[2]);
#if BARNEY_W9D_EARLY
            {
              // w9d: rf[0] is the nearest hit child now; get it in flight
              constexpr int W9D_KIND = !std::is_same<F,NoFilter>::value ? 2
                : (CUT ? 4 : (!BATCH ? 8 : (QN ? 0 : 1)));
              if constexpr ((BARNEY_W9D_KERN & W9D_KIND) != 0)
                if (dd[0] != INF) w9dPf<BARNEY_W9D_EARLY>(nodes,triV,rf[0]);
            }
#endif
#if BARNEY_W4A_PFDESC && BN_QN && (BARNEY_PF2_SITES & 2)
            // w4a: rf[0] (the descend target) is final here: prefetch it
            // into L1 before the rest of the sort, the pushes and the loop
            // overhead (1 = inner nodes only, 2 = also a leaf's first
            // triangles)
            if constexpr (QN) {
              if (BARNEY_W4A_PFDESC == 2 || !(rf[0] & WideNode4::LEAF))
                pf2Ref<QN>(nodes,triV,rf[0],BN_DHIT(dd[0]));
            }
#endif
#if BARNEY_W12B_PSORT
            // w12b: QN (m3q) walks use the partial sort of m3rq (no (1,3))
            if constexpr (QN) {
              if (BARNEY_W12B_PSORT == 1) cswap(dd[1],rf[1],dd[2],rf[2]);
            } else
#endif
            {
            cswap(dd[1],rf[1],dd[3],rf[3]);
            cswap(dd[1],rf[1],dd[2],rf[2]);
            }
#if BARNEY_W4A_PFDESC == 3 && BN_QN && (BARNEY_PF2_SITES & 2)
            if constexpr (QN) {
              if (!(rf[1] & WideNode4::LEAF))
                pf2Ref<QN>(nodes,triV,rf[1],BN_DHIT(dd[1]));
            }
#endif
#if BARNEY_W12B_PSORT
            if constexpr (QN) {
              if (BN_DHIT(dd[0])) {
                const bool v1 = BN_DHIT(dd[1]), v2 = BN_DHIT(dd[2]), v3 = BN_DHIT(dd[3]);
                if (spA + 2*ROW < S_END) {
                  const uint32_t p2 = spA + (v3 ? ROW : 0u);
                  const uint32_t p1 = p2 + (v2 ? ROW : 0u);
                  if (v3) stk.st(spA,rf[3],__float_as_uint(dd[3]));
                  if (v2) stk.st(p2,rf[2],__float_as_uint(dd[2]));
                  if (v1) stk.st(p1,rf[1],__float_as_uint(dd[1]));
                  spA = p1 + (v1 ? ROW : 0u);
                } else {
#pragma unroll
                  for (int k = 3; k >= 1; k--) {
                    if (!BN_DHIT(dd[k])) continue;
                    pushEnt(rf[k],__float_as_uint(dd[k]));
                  }
                }
                ref = rf[0];
                continue;
              }
            } else
#endif
            if (BN_DHIT(dd[0])) {
              // push the other hits, farthest deepest. Sorted, so the hits
              // are a prefix of dd[1..3]: entry k goes to sp+np-k, no
              // branches unless the shared part of the stack could overflow
              const bool v1 = BN_DHIT(dd[1]), v2 = BN_DHIT(dd[2]), v3 = BN_DHIT(dd[3]);
#if BARNEY_WIDE_LEAF_PAIR
              if (v1 && (rf[0] & rf[1] & WideNode4::LEAF)) {
                // both nearest hits are leaves: push only rf[3], rf[2]
#pragma unroll
                for (int k = 3; k >= 2; k--) {
                  if (!BN_DHIT(dd[k])) continue;
                  pushEnt(rf[k],__float_as_uint(dd[k]));
                }
                ref = rf[0]; ref2 = rf[1]; dist2 = dd[1];
                continue;
              }
#endif
              const int np = (int)v1 + (int)v2 + (int)v3;
              if (spA + 2*ROW < S_END) {
                const uint32_t top = spA + (uint32_t)np * ROW;
                if (v1) stk.st(top - 1*ROW,rf[1],__float_as_uint(dd[1]));
                if (v2) stk.st(top - 2*ROW,rf[2],__float_as_uint(dd[2]));
                if (v3) stk.st(top - 3*ROW,rf[3],__float_as_uint(dd[3]));
                spA = top;
#if BARNEY_WIDE_PREFETCH && BARNEY_WIDE_PF_PUSH
                // warm the caches for the children we will pop later
                if (v1) prefetchRef(nodes,triV,rf[1]);
# if !BARNEY_WIDE_PREFETCH_NEAREST_ONLY
                if (v2) prefetchRef(nodes,triV,rf[2]);
                if (v3) prefetchRef(nodes,triV,rf[3]);
# endif
#endif
              } else {
#pragma unroll
                for (int k = 3; k >= 1; k--) {
                  if (!BN_DHIT(dd[k])) continue;
                  pushEnt(rf[k],__float_as_uint(dd[k]));
                }
              }
#if BARNEY_WIDE_SPEC
              if (v1) specIssue(rf[1]);
              pfHit = false;
#endif
              ref = rf[0];
#if BARNEY_WIDE_STALLTAG
              if (!(ref & WideNode4::LEAF)) { wcN = loadWide(nodes,ref); sinkD ^= fold(wcN); }
#endif
              continue;
            }
#if BARNEY_W4D_IPOP && BN_WIDE_OCT == 5
            // no child hit: pop the entry read with the node
            if (ipOk) {
              spA -= ROW;
              if (__uint_as_float(ipe.y) <= tmax*SC) { ref = ipe.x; continue; }
            }
#endif
          } else {
            BN_TRAV_STAT(2);
            BN_PATH(ref);
#if BARNEY_WIDE_LEAF_PAIR
            if (ref2) {
              const uint32_t M = (1u << WideNode4::OFS_BITS)-1;
              const uint32_t oA = ref & M,  nA = (ref  & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
              const uint32_t oB = ref2 & M, nB = (ref2 & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
              ref2 = 0;
              const float4 *pA = triV + 3*oA, *pB = triV + 3*oB;
              const float4 *qA = pA + 3*min(1u,nA-1), *qB = pB + 3*min(1u,nB-1);
              // first two triangles of both leaves: twelve loads in flight
              const float4 a0 = __ldg(pA+0), a1 = __ldg(pA+1), a2 = __ldg(pA+2);
              const float4 b0 = __ldg(qA+0), b1 = __ldg(qA+1), b2 = __ldg(qA+2);
              const float4 c0 = __ldg(pB+0), c1 = __ldg(pB+1), c2 = __ldg(pB+2);
              const float4 e0 = __ldg(qB+0), e1 = __ldg(qB+1), e2 = __ldg(qB+2);
              auto test = [&](const float4 &A, const float4 &B, const float4 &C, uint32_t prim) {
                BN_TRAV_STAT(3);
                float t, u, v;
                bool hit = intersectMTfast(A,B,C,o,d,t0,tmax,t,u,v);
                if constexpr (CUT) hit = hit && !cut.rejects(t);
                if (hit && !accept(instID,prim,t,u,v)) hit = false;
                if (hit) { tmax = t; bestPrim = (int)prim; bary = vec2f(u,v); }
              };
              test(a0,a1,a2,oA);
              if (nA > 1) test(b0,b1,b2,oA+1);
              for (uint32_t i = 2; i < nA; i++)
                test(__ldg(pA+3*i),__ldg(pA+3*i+1),__ldg(pA+3*i+2),oA+i);
              if (dist2 <= tmax*SC) {
                test(c0,c1,c2,oB);
                if (nB > 1) test(e0,e1,e2,oB+1);
                for (uint32_t i = 2; i < nB; i++)
                  test(__ldg(pB+3*i),__ldg(pB+3*i+1),__ldg(pB+3*i+2),oB+i);
              }
              if (BN_TERM_HIT()) { BN_SINK_OUT(); return true; }
              goto popNext;
            }
#endif
            const uint32_t ofs = ref & ((1u << WideNode4::OFS_BITS)-1);
            const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
            const float4 *tp = triV + 3*ofs;
            // the pop after this leaf: read the top stack entry now, with
            // the triangle loads (POPSPEC: tied into the batch zero below),
            // instead of one LDS round trip after the tests. The same read
            // feeds the PF2 prefetch of that entry (one LDS per leaf).
#if BARNEY_WIDE_LEAF_POPSPEC
            constexpr bool PSPEC = BATCH && std::is_same<F,NoFilter>::value
              && BARNEY_WIDE_LEAF_TIE != 0;
#else
            constexpr bool PSPEC = false;
#endif
#if BARNEY_PF2_SITES & 2
            // not in the cut-plane kernel (m9): there the extra live
            // registers add spills (blobs+cut +2.5%)
            constexpr bool PF2ON = !CUT;
#else
            constexpr bool PF2ON = false;
#endif
            // the pop right after the leaf uses the entry read here
            constexpr bool TOPPOP = PSPEC || (PF2ON && BARNEY_PF2_TOPCACHE);
            const bool peOk = (PSPEC || PF2ON) && !BN_STK_AT_BASE(spA) && spA - ROW < S_END;
            StackEntry pe = make_uint2(0u,0u);
            if (peOk) pe = stk.ld(spA - ROW);
#if BARNEY_PF2_SITES & 2
            bool pf2Do = PF2ON && BARNEY_PF2_TOPPF && peOk && __uint_as_float(pe.y) <= tmax*SC;
# if BARNEY_PF2_EARLY == 1
            // issue before the leaf's triangle loads (more distance)
            if constexpr (PF2ON) pf2Ref<QN>(nodes,triV,pe.x,pf2Do);
            pf2Do = false;
# endif
# if BARNEY_PF2_LEAFREST
            // the rest of this leaf's triangles (loaded by the later
            // batches; each batch was a dependent round trip); not with a
            // per-hit filter (m13, alpha: +1%)
            auto pf2Rest = [&]() {
            if (PF2ON && std::is_same<F,NoFilter>::value && cnt > 2) {
              const char *q = (const char *)(tp + 6);
#  if BARNEY_PF2_LEAFREST == 1
              const uint32_t nb = cnt > 3 ? 96u : 48u;
              pf2Addr(q); pf2Addr(q+32);
              if (nb > 64) pf2Addr(q+64);
              pf2Addr(q+nb-1);
#  else
              const uintptr_t e = (uintptr_t)(tp + 3*min(cnt,(uint32_t)BARNEY_PF2_LEAFREST_MAX)) - 1;
#if BARNEY_W8_SOUPHIT
              // w8: keep m3's rolled loop (the w8 epilogue tipped NVVM
              // into a 4x unroll: +40 instructions in the leaf path)
#pragma unroll 1
#endif
              for (uintptr_t a = (uintptr_t)q & ~(uintptr_t)31; a <= e; a += 32)
                pf2Addr((const void *)a);
#  endif
            }
            };
#  if BARNEY_PF2_REST_LATE && BARNEY_WIDE_LEAF_BATCH > 1
            constexpr bool REST_LATE = BATCH && std::is_same<F,NoFilter>::value;
#  else
            constexpr bool REST_LATE = false;
#  endif
            if constexpr (!REST_LATE) pf2Rest();
# endif
# if BARNEY_PF2_EARLY == 2
            // 2: after LEAFREST (which does not wait for the stack read)
            if constexpr (PF2ON) pf2Ref<QN>(nodes,triV,pe.x,pf2Do);
            pf2Do = false;
# endif
#endif
#if BARNEY_WIDE_LEAF_BATCH > 1
            // all loads of a batch of triangles first (indices clamped to
            // the leaf's last triangle), then the tests in order: the
            // second triangle no longer waits for the first one's data
            // (only without a per-hit filter: m13's filter is register-heavy
            // and the batch made the alpha scene 6% slower)
            if constexpr (BATCH && std::is_same<F,NoFilter>::value)
            for (uint32_t i = 0; i < cnt; i += BARNEY_WIDE_LEAF_BATCH) {
              float4 TA[BARNEY_WIDE_LEAF_BATCH], TB[BARNEY_WIDE_LEAF_BATCH],
                     TC[BARNEY_WIDE_LEAF_BATCH];
#pragma unroll
              for (int j = 0; j < BARNEY_WIDE_LEAF_BATCH; j++) {
                const float4 *q = tp + 3*min(i+j,cnt-1);
                TA[j] = __ldg(q+0); TB[j] = __ldg(q+1); TC[j] = __ldg(q+2);
              }
#if (BARNEY_PF2_SITES & 2) && !BARNEY_PF2_EARLY
              if constexpr (PF2ON) if (i == 0) pf2Ref<QN>(nodes,triV,pe.x,pf2Do);
#endif
#if (BARNEY_PF2_SITES & 2) && BARNEY_PF2_LEAFREST
              if constexpr (REST_LATE) if (i == 0) pf2Rest();
#endif
#if BARNEY_WIDE_LEAF_TIE
              // ptxas issues the second slot's loads only after the first
              // slot's test has consumed its data (to save registers): two
              // load round trips per batch. The soup's w words are 0
              // (k_gatherTriangles), so z = OR of all w words of the batch
              // is an exact 0 that ptxas cannot prove; every test of the
              // batch runs on data + z, i.e. depends on all loads, and they
              // are issued together. (-4% at 4.2M, -10% at 125M triangles)
              uint32_t wb = 0u;
#pragma unroll
              for (int j = 0; j < BARNEY_WIDE_LEAF_BATCH; j++)
#if BARNEY_W8_SOUPHIT
                // v0.w / e1.w hold the prim record (W8Locality.h); e2.w
                // is 0, so (A|B)&C is still an exact 0 on all three loads
                wb |= (__float_as_uint(TA[j].w) | __float_as_uint(TB[j].w))
                  & __float_as_uint(TC[j].w);
#else
                wb |= __float_as_uint(TA[j].w) | __float_as_uint(TB[j].w)
                  | __float_as_uint(TC[j].w);
#endif
#if BARNEY_WIDE_LEAF_POPSPEC
              wb &= pe.y;   // still 0
#endif
              const float wz = __uint_as_float(wb);
# if BARNEY_WIDE_LEAF_TIE == 3
              // 3: z added in place to each slot's v0 and e2 (the operands
              // every first instruction of the test reads): no extra
              // registers
#pragma unroll
              for (int j = 0; j < BARNEY_WIDE_LEAF_BATCH; j++) {
# if BARNEY_W4D_TIE4 != 2
                TA[j].x += wz; TA[j].y += wz; TA[j].z += wz;
# endif
# if !BARNEY_W4D_TIE4
                TC[j].x += wz; TC[j].y += wz; TC[j].z += wz;
# endif
              }
              const vec3f &dT = d, &oT = o;
# else
              // 2: tests run on o + z, d + z (same speed; ptxas spilled the
              // node pointer for the 6 extra registers)
              const vec3f oT(o.x + wz, o.y + wz, o.z + wz);
              const vec3f dT(d.x + wz, d.y + wz, d.z + wz);
# endif
#else
              const vec3f &dT = d, &oT = o;
#endif
#pragma unroll
              for (int j = 0; j < BARNEY_WIDE_LEAF_BATCH; j++) {
                const vec3f &oj = oT;
#if BARNEY_WIDE_LEAF_UNCOND
                // every slot of the batch is tested, past the end the
                // clamped (last) triangle again: it cannot hit a second
                // time (t < tmax fails after its first hit, or misses
                // again). A conditional test let ptxas sink the slot's
                // loads into the condition, i.e. behind the first
                // triangle's test: two load round trips per batch.
                const uint32_t k = min(i+j,cnt-1);
                if (j == 0 || i+j < cnt) BN_TRAV_STAT(3);
#else
                if (i+j >= cnt) break;
                const uint32_t k = i+j;
                BN_TRAV_STAT(3);
#endif
                float t, u, v;
#if BARNEY_W4D_TIE4 && BARNEY_WIDE_LEAF_TIE == 3
                bool hit = intersectMTtie(TA[j],TB[j],TC[j],oj,dT,wz,t0,tmax,t,u,v);
#else
                bool hit = intersectMTfast(TA[j],TB[j],TC[j],oj,dT,t0,tmax,t,u,v);
#endif
                if constexpr (CUT) hit = hit && !cut.rejects(t);
                if (hit && !accept(instID,ofs+k,t,u,v)) hit = false;
                if (hit) {
                  tmax = t;
                  bestPrim = (int)(ofs+k);
                  bary = vec2f(u,v);
                }
              }
            }
            if constexpr (!(BATCH && std::is_same<F,NoFilter>::value))
#endif
            {
#if (BARNEY_PF2_SITES & 2) && !BARNEY_PF2_EARLY
            if constexpr (PF2ON) pf2Ref<QN>(nodes,triV,pe.x,pf2Do);
#endif
            for (uint32_t i = 0; i < cnt; i++, tp += 3) {
              BN_TRAV_STAT(3);
#if BARNEY_WIDE_SPEC
              float4 A, B, C;
              if (pfHit && i < 2) {
                A = *(const float4 *)(pf+(3*i+0)*BLOCK);
                B = *(const float4 *)(pf+(3*i+1)*BLOCK);
                C = *(const float4 *)(pf+(3*i+2)*BLOCK);
#if BARNEY_WIDE_SPEC_DEBUG
                {
                  const float4 GA = __ldg(tp), GB = __ldg(tp+1), GC = __ldg(tp+2);
                  bool bad = false;
                  for (int w = 0; w < 4; w++)
                    bad |= ((const uint32_t*)&A)[w] != ((const uint32_t*)&GA)[w]
                         || ((const uint32_t*)&B)[w] != ((const uint32_t*)&GB)[w]
                         || ((const uint32_t*)&C)[w] != ((const uint32_t*)&GC)[w];
                  if (bad) {
                    printf("SPECDBG leaf ref %x i %u\n",ref,i); __trap(); }
                }
#endif
              } else {
                A = __ldg(tp+0); B = __ldg(tp+1); C = __ldg(tp+2);
              }
#else
              const float4 A = __ldg(tp+0), B = __ldg(tp+1), C = __ldg(tp+2);
#endif
              float t, u, v;
              bool hit = intersectMTfast(A,B,C,o,d,t0,tmax,t,u,v);
              if constexpr (CUT) hit = hit && !cut.rejects(t);
#if BARNEY_W8_SOUPHIT && BARNEY_W8_FILTERIDS
              // w8: the prim record from the soup slot just loaded
              if (hit && !accept(instID,ofs+i,t,u,v,
                                 (int)__float_as_uint(A.w),
                                 (int)__float_as_uint(B.w))) hit = false;
#else
              if (hit && !accept(instID,ofs+i,t,u,v)) hit = false;
#endif
              if (hit) {
                // (the caller sets bestInst when tmax shrank)
                tmax = t;
                bestPrim = (int)(ofs+i);
                bary = vec2f(u,v);
              }
            }
            }
            if (BN_TERM_HIT()) { BN_SINK_OUT(); return true; }
            if (TOPPOP && peOk) {
              spA -= ROW;
              if (__uint_as_float(pe.y) <= tmax*SC) { ref = pe.x; continue; }
            }
          }
          // pop the nearest pending entry still in front of tmax
#if BARNEY_WIDE_LEAF_PAIR
        popNext:
#endif
          while (true) {
            if (BN_STK_AT_BASE(spA)) { BN_SINK_OUT(); return false; }
            spA -= ROW;
            const StackEntry ent = (spA < S_END) ? stk.ld(spA)
              : l_ent[localIdx(spA,S_END)];
            if (__uint_as_float(ent.y) <= tmax*SC) { ref = ent.x; break; }
          }
#if BARNEY_WIDE_PREFETCH && BARNEY_WIDE_PF_POP
          // the entry now on top is the likely next pop: warm it while
          // the popped node's subtree is walked
          if (!BN_STK_AT_BASE(spA) && spA - ROW < S_END)
            prefetchRef(nodes,triV,stk.ld(spA - ROW).x);
#endif
#if BARNEY_WIDE_STALLTAG
          if (!(ref & WideNode4::LEAF)) { wcN = loadWide(nodes,ref); sinkP += fold(wcN); }
#endif
#if BARNEY_WIDE_SPEC
          {
            const bool h0 = ref == pfRef0, h1 = ref == pfRef1;
            pfHit = (h0 | h1) && !BARNEY_WIDE_SPEC_NOREAD;
            if (pfHit) {
              const int j = h1 ? 1 : 0;
              // the newest group is the slot written last (pfNext^1)
              if (j == (pfNext ^ 1)) __pipeline_wait_prior(0);
              else __pipeline_wait_prior(1);
              pf = pf0 + j*7*BLOCK;
              if (j) pfRef1 = 0xffffffffu; else pfRef0 = 0xffffffffu;
            }
          }
#endif
        }
      }
#include "rtcore/cuda/W9bRefill.h"
    }

/* w5b: any-hit walk for warps of shadow rays only (W5bShadow.h):
   0 off, 1 warp-uniform (all active lanes are shadow rays), 2 per lane */
#ifndef BARNEY_W5B_SHADOW
# define BARNEY_W5B_SHADOW 1
#endif
#if BARNEY_W5B_SHADOW
#include "rtcore/cuda/W5bShadow.h"
#endif
#undef BN_STK_AT_BASE
#undef BN_TERM_HIT
    /*! WIDE_ONLY (mode 3): every BLAS has a 4-wide BVH (host-checked),
        so the binary BLAS path is not compiled in (-5% frame time: the
        union of both paths costs registers); mode 7 keeps both */
    namespace tri {
      /*! 4-wide walk of one triangle BLAS for the generic split kernels:
          'ray' is cuBQL's ray (object space here, tMax shrinks in place);
          leaves call intersectPrim(primIdx) like cuBQL's forEachPrim
          (returns the new tMax, < 0 = terminate). Stack in local memory:
          a shared-memory stack costs these kernels L1 capacity. */
      template<typename IntersectPrim>
      __device__ __forceinline__
      void wideForEachPrim(const WideNode *nodes, ::cuBQL::ray3f &ray,
                           const IntersectPrim &intersectPrim,
                           const void *w9dPrims = 0, bool w9dOn = false)
      {
        enum { DEPTH = 64 };
        uint2 s_ent[DEPTH];   // (ref, entry distance bits)
        int sp = 0;
        const float INF = __int_as_float(0x7f800000);
        const vec3f d = (const vec3f&)ray.direction;
        const vec3f rcp(1.f/d.x,1.f/d.y,1.f/d.z);
        const vec3f ood = (const vec3f&)ray.origin * rcp;
        uint32_t ref = 0;
        while (true) {
          bool popNext = false;
          if (!(ref & WideNode4::LEAF)) {
            // (never reached with BARNEY_WIDE_QUANT: BARNEY_WIDE_HOOK_MODE)
            const WideChildren wc = loadWide((const WideNode4 *)nodes,ref);
            const float4 lx = wc.lx, ly = wc.ly, lz = wc.lz;
            const float4 hx = wc.hx, hy = wc.hy, hz = wc.hz;
            const uint4  rr = wc.rr;
            float dd[4]; uint32_t rf[4] = { rr.x, rr.y, rr.z, rr.w };
            const float LX[4] = {lx.x,lx.y,lx.z,lx.w}, LY[4] = {ly.x,ly.y,ly.z,ly.w};
            const float LZ[4] = {lz.x,lz.y,lz.z,lz.w}, HX[4] = {hx.x,hx.y,hx.z,hx.w};
            const float HY[4] = {hy.x,hy.y,hy.z,hy.w}, HZ[4] = {hz.x,hz.y,hz.z,hz.w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const float x0 = fmaf(LX[k],rcp.x,-ood.x), x1 = fmaf(HX[k],rcp.x,-ood.x);
              const float y0 = fmaf(LY[k],rcp.y,-ood.y), y1 = fmaf(HY[k],rcp.y,-ood.y);
              const float z0 = fmaf(LZ[k],rcp.z,-ood.z), z1 = fmaf(HZ[k],rcp.z,-ood.z);
              const float tin
                = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),ray.tMin));
              const float tout
                = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),ray.tMax));
              dd[k] = (tin <= tout && rf[k] != WideNode4::EMPTY) ? tin : INF;
            }
            cswap(dd[0],rf[0],dd[1],rf[1]);
            cswap(dd[2],rf[2],dd[3],rf[3]);
            cswap(dd[0],rf[0],dd[2],rf[2]);
#if BARNEY_W9D_WFE
            // w9d: descend target in flight before the rest of the sort
            // and the pushes: an inner node's 4 sectors, or (2) a leaf's
            // first GeomGroup::Prim (8 bytes each)
            if (w9dOn && dd[0] != INF) {
              const uint32_t r0 = rf[0];
              if (!(r0 & WideNode4::LEAF)) {
                const char *np = (const char *)(nodes + r0);
# pragma unroll
                for (int q = 0; q < 4; q++) w9dPfAddr(np + 32*q);
              }
# if BARNEY_W9D_WFE >= 2
              else if (w9dPrims)
                w9dPfAddr((const char *)w9dPrims
                          + 8u*(r0 & ((1u << WideNode4::OFS_BITS)-1)));
# endif
            }
#endif
            cswap(dd[1],rf[1],dd[3],rf[3]);
            cswap(dd[1],rf[1],dd[2],rf[2]);
            if (dd[0] == INF) popNext = true;
            else {
              // farthest deepest; the hits are a prefix of dd[1..3]
              const bool v1 = dd[1] != INF, v2 = dd[2] != INF, v3 = dd[3] != INF;
              const int np = (int)v1 + (int)v2 + (int)v3;
              if (sp + 3 <= DEPTH) {
                if (v1) s_ent[sp+np-1] = make_uint2(rf[1],__float_as_uint(dd[1]));
                if (v2) s_ent[sp+np-2] = make_uint2(rf[2],__float_as_uint(dd[2]));
                if (v3) s_ent[sp+np-3] = make_uint2(rf[3],__float_as_uint(dd[3]));
                sp += np;
              } else {
#pragma unroll
                for (int k = 3; k >= 1; k--)
                  if (dd[k] != INF && sp < DEPTH)
                    s_ent[sp++] = make_uint2(rf[k],__float_as_uint(dd[k]));
              }
              ref = rf[0];
            }
          } else {
            const uint32_t ofs = ref & ((1u << WideNode4::OFS_BITS)-1);
            const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
#if BARNEY_W9D_WFE_TOP
            // w9d: the stack top is the next pop after this leaf's
            // (expensive, user-geometry) tests: get its node in flight
            if (w9dOn && sp > 0) {
              const uint2 e = s_ent[sp-1];
              if (!(e.x & WideNode4::LEAF) && __uint_as_float(e.y) <= ray.tMax) {
                const char *np = (const char *)(nodes + e.x);
# pragma unroll
                for (int q = 0; q < 4; q++) w9dPfAddr(np + 32*q);
              }
            }
#endif
            for (uint32_t i = 0; i < cnt; i++) {
              ray.tMax = fminf(ray.tMax,intersectPrim(ofs+i));
              if (ray.tMax < 0.f) return;
            }
            popNext = true;
          }
          if (popNext) {
            bool found = false;
            while (sp > 0) {
              const uint2 e = s_ent[--sp];
              if (__uint_as_float(e.y) <= ray.tMax) { ref = e.x; found = true; break; }
            }
            if (!found) return;
          }
        }
      }

      /*! BLAS handed to cuBQL after the wide walk did the work: an inner
          root whose two children are degenerate boxes at 3e38 (no ray
          reaches them before its tMax); were one reached anyway, its
          leaf re-tests primitive 0, which is harmless */
      __device__ __align__(16) const uint32_t g_emptyBlas[24] = {
        0u,0u,0u, 0u,0u,0u, 1u,0u,
        0x7f61b1e6u,0x7f61b1e6u,0x7f61b1e6u, 0x7f61b1e6u,0x7f61b1e6u,0x7f61b1e6u, 0u,0x00010000u,
        0x7f61b1e6u,0x7f61b1e6u,0x7f61b1e6u, 0x7f61b1e6u,0x7f61b1e6u,0x7f61b1e6u, 0u,0x00010000u };
    }

    template<bool WIDE_ONLY, bool CUT = false, typename F = tri::NoFilter,
             bool QNW = false, bool ANY = false, bool ANYQ = false>
    __device__ __forceinline__
    void traceTrianglesOnly(rtc::AccelHandle _world,
                            vec3f org,
                            vec3f dir,
                            float t0,
                            float t1,
                            TraceInterface::HitRecord *hitRecords,
                            int rayIdx,
                            bool terminateOnHit,
                            tri::StackEntry (*s_ent)[tri::BLOCK],
                            vec4f cutPlane = vec4f(0.f,0.f,0.f,-1e30f),
                            const F &filter = F(),
                            bool soupHits = false)
    {
      using namespace tri;
      BN_TRAV_STAT(0);
      BN_TRAV_RAYFLAGS(terminateOnHit ? 3 : 1);
      const CutTest cut{org,dir,cutPlane};
      InstanceGroup::DeviceRecord *model
        = (InstanceGroup::DeviceRecord *)_world;
      TraceInterface::HitRecord h;
      h.primID = -1;
      h.geomID = 0;
      h.instID = -1;
      h.tMax   = t1;
      h.triangleBarycentrics = vec2f(0.f);
      if (!model || !model->instanceRecords) {
        hitRecords[rayIdx] = h;
        return;
      }
      StackEntry l_ent[LOCAL_DEPTH];
      // lean stack (see LeanStack)
#if BARNEY_TRI_LEAN_STACK == 3
      const uint32_t S0 = (uint32_t)__cvta_generic_to_shared(&s_ent[0][0]);
      if (S0 != BARNEY_TRI_SMEM_OFS) __trap();  // see LeanStack
      const LeanStack stk{};
#else
      const uint32_t S0 = 0;
      const LeanStack stk{(char *)&s_ent[0][0]};
#endif
      const uint32_t S_END = stk.sEnd();

      const Node *tlasNodes = model->bvh.nodes;
      const uint32_t *tlasPrimIDs = model->bvh.primIDs;
      const Node *nodes = tlasNodes;
      const float4 *triV = 0;
      const InstanceGroup::InstanceRecord *inst = 0;

      vec3f o = org, d = dir;
      vec3f rcp(1.f/d.x,1.f/d.y,1.f/d.z);
      vec3f ood = o * rcp;
      // finite: empty wide-node slots are all-+inf boxes (always a miss)
      float tmax = fminf(t1,3.402823466e38f);

      int  bestPrim = -1, bestInst = -1;
      int  instID = -1;
      // spA: this thread's next free stack entry; blasBase: spA at the
      // binary BLAS entry (~0u = in the TLAS)
      uint32_t spA = S0 + threadIdx.x*(uint32_t)sizeof(StackEntry);
      uint32_t blasBase = ~0u;
      uint64_t admin = loadAdmin(nodes,0);

      bool terminated = false;
      while (true) {
        // ---- descend inner nodes until a leaf or a dead end
        bool leaf = false;
        while (true) {
          if (countOf(admin) != 0) {
            if (blasBase != ~0u) { leaf = true; break; }
            // instance leaf (two-level BVH: one instance per TLAS leaf)
            const uint32_t ofs = offsetOf(admin);
            instID = tlasPrimIDs ? tlasPrimIDs[ofs] : ofs;
            inst = model->instanceRecords + instID;
            o = xfmPoint(inst->worldToObjectXfm,org);
            d = xfmVector(inst->worldToObjectXfm,dir);
            if (d.x == 0.f) d.x = 1e-20f;
            if (d.y == 0.f) d.y = 1e-20f;
            if (d.z == 0.f) d.z = 1e-20f;
            if (inst->group.wide4) {
              // whole BLAS as a 4-wide BVH, then back to the TLAS
              const float tBefore = tmax;
#if BN_QN && BARNEY_P4A_HYBRID == 2
              // p4a: the m3q kernel (QNW) walks the 64-byte copies, the
              // m3 kernel the 128-byte octant visit (host: m3q iff every
              // BLAS has a quantized copy)
              bool done;
# if BARNEY_W5B_SHADOW
              // w5b (m19): warps whose active rays are all shadow rays
              // (BARNEY_W5B_SHADOW 2: every shadow lane) take the any-hit
              // walk; the vote only picks a walk, both are exact. ANYQ:
              // the any-hit walk reads the 64-byte quantized copies (m19
              // launched with qnWalk 2), else the 128-byte nodes
              if (ANY && (BARNEY_W5B_SHADOW == 2 ? terminateOnHit
                          : __all_sync(__activemask(),terminateOnHit)))
                done = traverseWide4Any<ANYQ>
                  ((const WideNode *)(ANYQ ? inst->group.wide4q
                                      : inst->group.wide4),
                   inst->group.triV,o,d,t0,tmax,
                   bestPrim,h.triangleBarycentrics,
                   spA,stk,l_ent);
              else
# endif
              done
                = traverseWide4<CUT,F,WIDE_ONLY,QNW>(cut,filter,
                                     (const WideNode *)(QNW ? inst->group.wide4q
                                                        : inst->group.wide4),
                                     inst->group.triV,o,d,t0,tmax,
                                     bestPrim,instID,
                                     h.triangleBarycentrics,terminateOnHit,
                                     spA,stk,l_ent);
#elif BN_QN && BARNEY_P4A_HYBRID
              // p4a: m3 walks the 64-byte quantized copy where the BLAS has
              // one (large BLASes, see BARNEY_P4A_QMIN), else the 128-byte
              // octant visit
              constexpr bool QOK = WIDE_ONLY && !CUT
                && std::is_same<F,tri::NoFilter>::value;
              bool done;
              if (QOK && inst->group.wide4q)
                done = traverseWide4<CUT,F,WIDE_ONLY,true>(cut,filter,
                                     (const WideNode *)inst->group.wide4q,
                                     inst->group.triV,o,d,t0,tmax,
                                     bestPrim,instID,
                                     h.triangleBarycentrics,terminateOnHit,
                                     spA,stk,l_ent);
              else
                done = traverseWide4<CUT,F,WIDE_ONLY,false>(cut,filter,
                                     (const WideNode *)inst->group.wide4,
                                     inst->group.triV,o,d,t0,tmax,
                                     bestPrim,instID,
                                     h.triangleBarycentrics,terminateOnHit,
                                     spA,stk,l_ent);
#else
              const bool done
                = traverseWide4<CUT,F,WIDE_ONLY>(cut,filter,
# if BN_QN
                                     // w4a: m3 walks the quantized copy
                                     (const WideNode *)((WIDE_ONLY && !CUT
                                                         && std::is_same<F,tri::NoFilter>::value)
                                                        ? inst->group.wide4q : inst->group.wide4),
# else
                                     (const WideNode *)inst->group.wide4,
# endif
                                     inst->group.triV,o,d,t0,tmax,
                                     bestPrim,instID,
                                     h.triangleBarycentrics,terminateOnHit,
                                     spA,stk,l_ent);
#endif
              // hits are accepted only below tmax: it shrank iff the best
              // hit is now in this instance
              if (tmax < tBefore) bestInst = instID;
              if (done) {
                terminated = true;
                break;
              }
              o = org; d = dir;
              break; // dead end in the TLAS: pop
            }
            if constexpr (WIDE_ONLY) break; // host guarantees wide4
            rcp = vec3f(1.f/d.x,1.f/d.y,1.f/d.z);
            ood = o * rcp;
            nodes = inst->group.bvhNodes;
            triV  = inst->group.triV;
            blasBase = spA;
            admin = loadAdmin(nodes,0);
            continue;
          }
          const uint32_t c = offsetOf(admin);
          const float4 *np = (const float4 *)(nodes + c);
          const float4 a0 = __ldg(np+0), a1 = __ldg(np+1);
          const float4 b0 = __ldg(np+2), b1 = __ldg(np+3);
          float tinA, tinB;
          const bool hA = slab(a0,a1,rcp,ood,t0,tmax,tinA);
          const bool hB = slab(b0,b1,rcp,ood,t0,tmax,tinB);
          if (hA && hB) {
            const bool aFirst = tinA <= tinB;
            const uint32_t farIdx = aFirst ? c+1 : c;
            const float    farT   = aFirst ? tinB : tinA;
            if (spA < S_END) {
              stk.st(spA,farIdx,__float_as_uint(farT));
            } else if (spA < S_END + LOCAL_DEPTH*ROW) {
              l_ent[localIdx(spA,S_END)] = make_uint2(farIdx,__float_as_uint(farT));
            } else {
              break; // stack overflow (cannot happen for sane trees): drop
            }
            spA += ROW;
            admin = adminOf(aFirst ? a1 : b1);
          } else if (hA) {
            admin = adminOf(a1);
          } else if (hB) {
            admin = adminOf(b1);
          } else {
            break;
          }
        }

        if (leaf) {
          // ---- leaf: contiguous triangles in BVH prim order
          const uint32_t ofs = offsetOf(admin), cnt = countOf(admin);
          for (uint32_t i = 0; i < cnt; i++) {
            const uint32_t primIdx = ofs + i;
            if (triV) {
              const float4 A = __ldg(triV + 3*primIdx+0);
              const float4 B = __ldg(triV + 3*primIdx+1);
              const float4 C = __ldg(triV + 3*primIdx+2);
              float t, u, v;
              if (!intersectMT(A,B,C,o,d,t0,tmax,t,u,v)) continue;
              if constexpr (CUT) if (cut.rejects(t)) continue;
              tmax = t;
              bestPrim = (int)primIdx;
              bestInst = instID;
              h.triangleBarycentrics = vec2f(u,v);
              continue;
            }
            cuBQL::triangle_t<float> T;
            {
              // no contiguous copy (BARNEY_CONFIG=triSoup=off): indexed fetch
              const GeomGroup::DeviceRecord &group = inst->group;
              const GeomGroup::Prim prim = group.prims[primIdx];
              const Geom::SBTHeader *header = (const Geom::SBTHeader *)
                (group.sbt + prim.geomID * group.sbtEntrySize);
              const vec3i idx = header->triangles.indices[prim.primID];
              (vec3f&)T.a = header->triangles.vertices[idx.x];
              (vec3f&)T.b = header->triangles.vertices[idx.y];
              (vec3f&)T.c = header->triangles.vertices[idx.z];
            }
            const ::cuBQL::ray3f ray((const cuBQL::vec3f&)o,
                                     (const cuBQL::vec3f&)d, t0, tmax);
            cuBQL::RayTriangleIntersection_t<float> isec;
            if (!isec.compute(ray,T,false)) continue;
            if constexpr (CUT) if (cut.rejects(isec.t)) continue;
            tmax = isec.t;
            bestPrim = (int)primIdx;
            bestInst = instID;
            h.triangleBarycentrics = vec2f(isec.u,isec.v);
          }
          if (terminateOnHit && bestPrim >= 0) break;
        }
        if (terminated) break;

        // ---- pop the nearest pending node still in front of tmax
        bool done = false;
        while (true) {
          if (spA == blasBase) {
            nodes = tlasNodes;
            o = org; d = dir;
            rcp = vec3f(1.f/d.x,1.f/d.y,1.f/d.z);
            ood = o * rcp;
            blasBase = ~0u;
          }
          if (spA + (SMEM_DEPTH-1)*ROW < S_END) { done = true; break; } // sp == 0
          spA -= ROW;
          const StackEntry ent = (spA < S_END) ? stk.ld(spA)
            : l_ent[localIdx(spA,S_END)];
          const uint32_t idx = ent.x;
          if (__uint_as_float(ent.y) > tmax) continue;
          admin = loadAdmin(nodes,idx);
          break;
        }
        if (done) break;
      }

      if (bestPrim >= 0) {
#if BARNEY_W8_SOUPHIT
        // fused frame (W8Locality.h): record the soup slot; the geomID
        // comes from the slot's v0.w (the line this ray just tested),
        // not from prims[] (a separate 1-GB array at 125M triangles)
        const GeomGroup::DeviceRecord &bg = model->instanceRecords[bestInst].group;
        if (soupHits && bg.triV) {
          h.primID = bestPrim;
#ifndef BARNEY_W8_ONEGEOM
# define BARNEY_W8_ONEGEOM 1
#endif
          // one-geometry groups (and occlusion rays) need no load
          h.geomID = W8_SOUP_FLAG
            | (terminateOnHit ? W8_OCC_FLAG
               : (BARNEY_W8_ONEGEOM && bg.w8OneGeom) ? 0
               : (int)__float_as_uint
               (__ldg((const float *)(bg.triV + 3*(uint32_t)bestPrim) + 3)));
#if BARNEY_W8_EPIIDS
        } else if (bg.triV) {
          // non-fused frames: the real prim record from the slot's w
          // words (the line this ray just tested) instead of prims[]
          const float *sw = (const float *)(bg.triV + 3*(uint32_t)bestPrim);
          h.primID = (int)__float_as_uint(__ldg(sw + 7));
          h.geomID = (int)__float_as_uint(__ldg(sw + 3));
#endif
        } else {
          const GeomGroup::Prim prim = bg.prims[bestPrim];
          h.primID = prim.primID;
          h.geomID = prim.geomID;
        }
#else
        const GeomGroup::Prim prim
          = model->instanceRecords[bestInst].group.prims[bestPrim];
        h.primID = prim.primID;
        h.geomID = prim.geomID;
#endif
        h.instID = bestInst;
        h.tMax   = tmax;
      }
      hitRecords[rayIdx] = h;
    }

#include "rtcore/cuda/AsyncTri.h"
#include "rtcore/cuda/TreeletTrace.h"

#else
    __device__ __forceinline__
    void traceTrianglesOnly(rtc::AccelHandle _world,
                            vec3f org,
                            vec3f dir,
                            float t0,
                            float t1,
                            TraceInterface::HitRecord *hitRecords,
                            int rayIdx,
                            bool terminateOnHit)
    {
      using Triangle3f = cuBQL::triangle_t<float>;
      using RayTriangleIntersection = cuBQL::RayTriangleIntersection_t<float>;

      InstanceGroup::DeviceRecord *model
        = (InstanceGroup::DeviceRecord *)_world;
      TraceInterface::HitRecord h;
      h.primID = -1;
      h.geomID = 0;
      h.instID = -1;
      h.tMax   = t1;
      h.triangleBarycentrics = vec2f(0.f);
      if (!model || !model->instanceRecords) {
        hitRecords[rayIdx] = h;
        return;
      }
      ::cuBQL::ray3f ray((const cuBQL::vec3f&)org,
                         (const cuBQL::vec3f&)dir,
                         t0,t1);
      const InstanceGroup::InstanceRecord *inst = 0;
      int instID = -1;
      auto intersectPrim = [&](uint32_t primIdx) -> float
      {
        const GeomGroup::DeviceRecord &group = inst->group;
        const GeomGroup::Prim prim = group.prims[primIdx];
        vec3f v0, v1, v2;
        if (group.triV) {
          // contiguous per-prim vertices (same values as below)
          // soup is (v0, e1, e2): not bit-identical to the indexed fetch
          const float4 a = group.triV[3*primIdx+0];
          const float4 b = group.triV[3*primIdx+1];
          const float4 c = group.triV[3*primIdx+2];
          v0 = vec3f(a.x,a.y,a.z);
          v1 = v0 + vec3f(b.x,b.y,b.z); v2 = v0 + vec3f(c.x,c.y,c.z);
        } else {
          const Geom::SBTHeader *header
            = (const Geom::SBTHeader *)(group.sbt + prim.geomID * group.sbtEntrySize);
          const vec3i indices = header->triangles.indices[prim.primID];
          v0 = header->triangles.vertices[indices.x];
          v1 = header->triangles.vertices[indices.y];
          v2 = header->triangles.vertices[indices.z];
        }
        Triangle3f tri;
        tri.a = (const cuBQL::vec3f&)v0;
        tri.b = (const cuBQL::vec3f&)v1;
        tri.c = (const cuBQL::vec3f&)v2;
        RayTriangleIntersection isec;
        if (!isec.compute(ray,tri,false))
          return h.tMax;
        // opaque world, no cut plane: every closer hit is accepted
        h.tMax   = isec.t;
        h.primID = prim.primID;
        h.geomID = prim.geomID;
        h.instID = instID;
        h.triangleBarycentrics = vec2f(isec.u,isec.v);
        // occlusion-only ray: any hit will do, cull everything else
        return terminateOnHit ? -1.f : h.tMax;
      };
      auto enterBlas = [&](cuBQL::ray3f &out_ray,
                           cuBQL::bvh3f &out_bvh,
                           int id)
      {
        instID = id;
        inst = model->instanceRecords + id;
        (vec3f&)out_ray.origin    = xfmPoint(inst->worldToObjectXfm,org);
        (vec3f&)out_ray.direction = xfmVector(inst->worldToObjectXfm,dir);
        out_bvh = {0,0,0,0};
        out_bvh.nodes = inst->group.bvhNodes;
      };
      auto leaveBlas = [&]() -> void { inst = 0; };
      ::cuBQL::shrinkingRayQuery::twoLevel::forEachPrim
          (enterBlas,leaveBlas,intersectPrim,model->bvh,ray);
      hitRecords[rayIdx] = h;
    }
#endif

    template<typename UserDispatch>
    __device__ __forceinline__
    void TraceInterface::traceRayT(rtc::AccelHandle _world,
                                   vec3f org,
                                   vec3f dir,
                                   float t0,
                                   float t1,
                                   void *prdPtr,
                                   vec4f cutPlane)
    {
      bool dbg = false;
      
      using Triangle3f = cuBQL::triangle_t<float>;
      using RayTriangleIntersection = cuBQL::RayTriangleIntersection_t<float>;
      
      if (fabsf(dir.x) < 1e-6f) dir.x = 1e-6f;
      if (fabsf(dir.y) < 1e-6f) dir.y = 1e-6f;
      if (fabsf(dir.z) < 1e-6f) dir.z = 1e-6f;

      /* read the mode into a local before any call: callees receive
         *this, so a member read later could not be constant-folded */
      const int mode = traceMode;
      const int qnw  = qnWalk;
      if (mode == 3 || mode == 7 || mode == 9 || mode == 19) {
#if BARNEY_TRI_TRAVERSE_V2
        __shared__ tri::StackEntry s_ent[tri::SMEM_DEPTH][tri::BLOCK];
        const int idx = getLaunchIndex().x + getLaunchDims().x * getLaunchIndex().y;
#if BARNEY_W5B_SHADOW
        // w5b: m19 = m3 whose warps of shadow rays only take the any-hit
        // BLAS walk (W5bShadow.h; own kernel: in the m3 kernel the
        // second walk cost the closest-hit walk registers). p5: qnWalk
        // as m3q (1: closest-hit walk on the 64-byte nodes, any-hit walk
        // on the 128-byte nodes; 2: both on the 64-byte nodes)
        if (mode == 19) {
# if BN_QN && BARNEY_P4A_HYBRID == 2
          if (qnw == 2)
            traceTrianglesOnly<true,false,tri::NoFilter,true,true,true>
              (_world,org,dir,t0,t1,hitRecords,idx,terminateOnHit,s_ent,
               vec4f(0.f,0.f,0.f,-1e30f),tri::NoFilter(),soupHits != 0);
          else if (qnw == 1)
            traceTrianglesOnly<true,false,tri::NoFilter,true,true,false>
              (_world,org,dir,t0,t1,hitRecords,idx,terminateOnHit,s_ent,
               vec4f(0.f,0.f,0.f,-1e30f),tri::NoFilter(),soupHits != 0);
          else
# endif
            traceTrianglesOnly<true,false,tri::NoFilter,false,true,false>
              (_world,org,dir,t0,t1,hitRecords,idx,terminateOnHit,s_ent,
               vec4f(0.f,0.f,0.f,-1e30f),tri::NoFilter(),soupHits != 0);
        } else
#endif
#if BN_QN && BARNEY_P4A_HYBRID == 2
        if (mode == 3 && qnw)
          traceTrianglesOnly<true,false,tri::NoFilter,true>
            (_world,org,dir,t0,t1,hitRecords,idx,terminateOnHit,s_ent,
             vec4f(0.f,0.f,0.f,-1e30f),tri::NoFilter(),soupHits != 0);
        else
#endif
        if (mode == 3)
          traceTrianglesOnly<true>(_world,org,dir,t0,t1,hitRecords,idx,
                                   terminateOnHit,s_ent,
                                   vec4f(0.f,0.f,0.f,-1e30f),tri::NoFilter(),
                                   soupHits != 0);
        else if (mode == 9)
          traceTrianglesOnly<true,true>(_world,org,dir,t0,t1,hitRecords,idx,
                                        terminateOnHit,s_ent,
                                        cutPlane,tri::NoFilter(),
                                        soupHits != 0);
        else
          traceTrianglesOnly<false>(_world,org,dir,t0,t1,hitRecords,idx,
                                    terminateOnHit,s_ent,
                                    vec4f(0.f,0.f,0.f,-1e30f),tri::NoFilter(),
                                    soupHits != 0);
#else
        traceTrianglesOnly(_world,org,dir,t0,t1,hitRecords,
                           getLaunchIndex().x
                           + getLaunchDims().x * getLaunchIndex().y,
                           terminateOnHit);
#endif
        return;
      }
      const bool traverseOnly
        = (mode == 1 || mode == 3 || mode == 4 || mode == 5 || mode == 7
           || mode == 9 || mode == 12 || mode == 13 || mode == 16 || mode == 18
           || mode == 19);
      prd = prdPtr;
      world.org = org;
      world.dir = dir;
      tMin = t0;
      accepted.tMax = t1;
      accepted.primID = -1;
      accepted.instID = -1;
      acceptedSBT = 0;

      InstanceGroup::DeviceRecord *model
        = (InstanceGroup::DeviceRecord *)_world;
      const int splitRayIdx
        = getLaunchIndex().x + getLaunchDims().x * getLaunchIndex().y;
#if BARNEY_TRI_TRAVERSE_V2
      if (mode == 13) {
        // triangles-only world with stochastic coverage: lean 4-wide
        // traversal; each candidate runs the triangle filter (cut plane,
        // hit IDs, coverage) through this TraceInterface, as in m4
        if (!model || !model->instanceRecords) {
          hitRecords[splitRayIdx].primID = -1;
          return;
        }
        auto filter = [&](int instID, uint32_t primIdx,
                          float t, float u, float v,
                          int soupGeomID = -1, int soupPrimID = -1) -> bool
        {
          const InstanceGroup::InstanceRecord *inst
            = model->instanceRecords + instID;
          const GeomGroup::DeviceRecord &group = inst->group;
          // w8: the prim record from the soup's w words (no prims[] load)
          const GeomGroup::Prim prim = soupGeomID >= 0
            ? GeomGroup::Prim{soupGeomID,soupPrimID}
            : group.prims[primIdx];
#if BARNEY_W8_SOUPHIT && BARNEY_W8_FILTERIDS
          // the slot the traversal just tested (L1): the constant-
          // coverage filter takes its vertices from here
          debugValue = soupGeomID >= 0
            ? (uint64_t)(uintptr_t)(group.triV + 3*primIdx) : 0ull;
#endif
          Geom::SBTHeader *header = (Geom::SBTHeader *)
            (group.sbt + prim.geomID * group.sbtEntrySize);
          currentInstance = inst;
          geomData = header+1;
          current.primID = prim.primID;
          current.geomID = prim.geomID;
          current.instID = instID;
          current.tMax   = t;
          current.triangleBarycentrics = vec2f(u,v);
          rejectThisHit = false;
          UserDispatch::template filterHit<true>(header->kind,true,*this);
          return !rejectThisHit;
        };
        __shared__ tri::StackEntry s_ent[tri::SMEM_DEPTH][tri::BLOCK];
        traceTrianglesOnly<true,false>(_world,org,dir,t0,t1,hitRecords,
                                       splitRayIdx,terminateOnHit,
                                       s_ent,
                                       vec4f(0.f,0.f,0.f,-1e30f),filter,
                                       soupHits != 0);
        return;
      }
#endif
      if (mode == 2 || mode == 8 || mode == 15 || mode == 17) {
        // ---- resolve: shade the recorded closest hit exactly once
        // (mode 8: triangles-only worlds, no function pointers at all)
        if (!model || !model->instanceRecords) return;
        const HitRecord h = hitRecords[splitRayIdx];
        if (h.primID < 0) return;
        currentInstance = model->instanceRecords + h.instID;
        object.org = xfmPoint(currentInstance->worldToObjectXfm,world.org);
        object.dir = xfmVector(currentInstance->worldToObjectXfm,world.dir);
        const GeomGroup::DeviceRecord &group = currentInstance->group;
        Geom::SBTHeader *header
          = (Geom::SBTHeader *)(group.sbt + h.geomID * group.sbtEntrySize);
        geomData = header+1;
        current.primID = h.primID;
        current.geomID = h.geomID;
        current.instID = h.instID;
        current.tMax   = h.tMax;
        current.triangleBarycentrics = h.triangleBarycentrics;
        accepted = current;
        rejectThisHit = false;
        if (mode == 8) {
          UserDispatch::resolveTriangles(*this);
          return;
        }
        if (mode == 17) {
          // AMR-only worlds (m16 traverse): triangles + the AMR volume
          // resolve inline, capped registers (m2: 254, 7% occupancy)
          if (group.isTrianglesGroup) UserDispatch::resolveTriangles(*this);
          else UserDispatch::resolveAmr(header->kind,*this);
          return;
        }
        if (mode == 15) {
          // modes 1/12 worlds: triangles + known user-geometry kinds only
          if (group.isTrianglesGroup) UserDispatch::resolveTriangles(*this);
          else UserDispatch::resolveUser(header->kind,*this);
          return;
        }
        if (group.isTrianglesGroup && UserDispatch::resolveTriangles(*this))
          return;
        if (header->resolve) {
          // user geometry: one program shades the recorded hit
          header->resolve(*this);
        } else {
          // triangles: the legacy any-hit does the shading
          if (header->ah) header->ah(*this);
          if (!rejectThisHit && header->ch) header->ch(*this);
        }
        return;
      }
      // Rejecting invalid instance transforms can leave an empty world.
      if (!model || !model->instanceRecords) {
        if (traverseOnly) hitRecords[splitRayIdx].primID = -1;
        return;
      }
      
      if (mode == 18) {
        // volumes after the triangle pass (m3): start from its recorded
        // hit; the volumes are traversed only up to it
        const HitRecord h = hitRecords[splitRayIdx];
        if (h.primID >= 0) {
          const GeomGroup::DeviceRecord &g
            = model->instanceRecords[h.instID].group;
          accepted.tMax   = h.tMax;
          accepted.primID = h.primID;
          accepted.geomID = h.geomID;
          accepted.instID = h.instID;
          accepted.triangleBarycentrics = h.triangleBarycentrics;
          acceptedSBT = (Geom::SBTHeader *)(g.sbt + h.geomID * g.sbtEntrySize);
          t1 = h.tMax;
        }
      }
      ::cuBQL::ray3f ray((const cuBQL::vec3f&)world.org,
                         (const cuBQL::vec3f&)world.dir,
                         t0,t1);

      auto intersectPrim = [&,this](uint32_t primIdx) -> float
      {
        GeomGroup::DeviceRecord *group 
          = (GeomGroup::DeviceRecord *)&this->currentInstance->group;
        GeomGroup::Prim *prims = group->prims;
        GeomGroup::Prim prim = prims[primIdx];
        current.primID = prim.primID;
        current.geomID = prim.geomID;
        current.tMax = accepted.tMax;
        uint8_t *geomSBT = group->sbt + prim.geomID  * group->sbtEntrySize;
        Geom::SBTHeader *header
          = (Geom::SBTHeader *)geomSBT;
        this->geomData = (header+1);
        if (group->isTrianglesGroup) {
          // (the generic kernels keep the indexed fetch: in these
          // register-bound kernels the contiguous-vertex path measured
          // slower -- legacy +3%, filter kernel +2.5%; only the lean
          // triangles-only path uses group->triV)
          vec3i indices = header->triangles.indices[prim.primID];
          vec3f v0 = header->triangles.vertices[indices.x];
          vec3f v1 = header->triangles.vertices[indices.y];
          vec3f v2 = header->triangles.vertices[indices.z];

          Triangle3f tri;
          tri.a = (const cuBQL::vec3f&)v0;
          tri.b = (const cuBQL::vec3f&)v1;
          tri.c = (const cuBQL::vec3f&)v2;

          RayTriangleIntersection isec;
          bool hadHit = isec.compute(ray,tri,dbg);
          
          if (!hadHit)
            return accepted.tMax;
          this->current.triangleBarycentrics.x = isec.u;
          this->current.triangleBarycentrics.y = isec.v;
          this->current.tMax = isec.t;
        } else if (mode == 3) {
          // triangles-only split kernel: the host selects it only for
          // worlds without user geometry
          return accepted.tMax;
        } else if (mode == 1 || mode == 4 || mode == 5 || mode == 12 || mode == 16
                   || mode == 18) {
          // split trace: geometry-only intersection via compile-time
          // dispatch; the host only selects this kernel when every user
          // geometry in the world has a known kind. Only mode 5 includes
          // the (large) volume samplers.
          // mode 16: AMR volumes only (host-checked), dispatched inline:
          // no call to the all-kinds dispatcher, so the kernel keeps its
          // own register count
          // (mode 16 runs with SplitTraceDispatchAmr, whose intersectAll
          // is the inline AMR program; selecting it by type keeps it out
          // of the kernels where 'mode' is not constant-folded here)
          const bool known
            = (mode == 5 || mode == 16 || mode == 18)
            ? UserDispatch::intersectAll(header->kind,*this)
            : UserDispatch::intersect(header->kind,*this);
          if (!known)
            return accepted.tMax;
          if (current.tMax >= accepted.tMax)
            return accepted.tMax;
        } else {
          if (header->user.intersect)
            header->user.intersect(*this);
          if (current.tMax >= accepted.tMax)
            return accepted.tMax;
        }
        if (mode == 12 && cutPlane.w > -1e28f) {
          // cut-only world: the plane test is the whole filter
          const vec3f P = world.org + current.tMax * world.dir;
          if (dot(vec3f(cutPlane.x,cutPlane.y,cutPlane.z),P) + cutPlane.w < 0.f)
            return accepted.tMax;
        }
        rejectThisHit = false;
        // (mode 16: opaque triangles, no cut plane -- host-checked -- and
        // volumes never filter: nothing to filter, no call)
        if (mode == 4 || mode == 5) {
          // filtering split kernel: cut plane + coverage, inline, through
          // the renderer's compile-time hook (no shading, no calls)
          if (mode == 4)
            UserDispatch::template filterHit<true>(header->kind,
                                                   group->isTrianglesGroup,*this);
          else
            UserDispatch::template filterHit<false>(header->kind,
                                                    group->isTrianglesGroup,*this);
        } else if (!traverseOnly) {
          if (header->ah) header->ah(*this);
        }
        // modes 1/3: the host selects them only for all-opaque worlds
        // without a cut plane, so no candidate can be rejected and any-hit
        // (shading) is deferred to the resolve pass
        if (!rejectThisHit) {
          accepted.tMax = current.tMax;
          accepted.primID = current.primID;
          accepted.geomID = current.geomID;
          accepted.instID = current.instID;
          accepted.triangleBarycentrics = current.triangleBarycentrics;
          acceptedSBT = header;
          // occlusion-only ray (split modes only): any hit will do
          if (traverseOnly && terminateOnHit) return -1.f;
        }
        return accepted.tMax;
      };
      auto enterBlas = [&,this,model]
        (cuBQL::ray3f &out_ray,
         cuBQL::bvh3f &out_bvh,
         int instID) 
      {
        this->current.instID  = instID;
        this->currentInstance = model->instanceRecords+current.instID;
        this->object.org
          = xfmPoint(currentInstance->worldToObjectXfm,world.org);
        this->object.dir
          = xfmVector(currentInstance->worldToObjectXfm,world.dir);
        (vec3f&)out_ray.origin    = object.org;
        (vec3f&)out_ray.direction = object.dir;
        out_bvh = {0,0,0,0};
        out_bvh.nodes = currentInstance->group.bvhNodes;
#if BARNEY_TRI_TRAVERSE_V2
        // m18: the triangles were traced by m3 already
        if (mode == 18 && currentInstance->group.isTrianglesGroup) {
          out_bvh.nodes = (cuBQL::bvh3f::Node *)tri::g_emptyBlas;
          return;
        }
#endif
#if BARNEY_TRI_TRAVERSE_V2 && BARNEY_GENERIC_TRAVERSE_V2
        // volume kernel only (m5, uncapped): in the register-capped
        // kernels m1/m12 the extra code alone costs 10-25% (spills)
        if (BARNEY_WIDE_HOOK_MODE(mode) && currentInstance->group.wide4) {
          // triangle BLAS with a 4-wide BVH: walk it here (cuBQL's ray in
          // object space, tMax shrinking in place), then give cuBQL an
          // empty BLAS; user geometry and volumes stay on cuBQL
          const cuBQL::vec3f so = ray.origin, sd = ray.direction;
          (vec3f&)ray.origin    = object.org;
          (vec3f&)ray.direction = object.dir;
          if (ray.direction.x == 0.f) ray.direction.x = 1e-20f;
          if (ray.direction.y == 0.f) ray.direction.y = 1e-20f;
          if (ray.direction.z == 0.f) ray.direction.z = 1e-20f;
          tri::wideForEachPrim((const WideNode *)currentInstance->group.wide4,
                               ray,intersectPrim,currentInstance->group.prims,
                               ((BARNEY_W9D_WFE_MODES >> mode) & 1) != 0);
          ray.origin = so; ray.direction = sd;
          out_bvh.nodes = (cuBQL::bvh3f::Node *)tri::g_emptyBlas;
        }
#endif
      };
      auto leaveBlas = [this]() -> void {
        currentInstance = 0;
      };

      // w9d: L1 prefetch in cuBQL's binary walk (CUBQL_W9D_PF, child
      // pairs of both children before the box tests) only in the modes
      // of BARNEY_W9D_CUBQL (bit m set = mode m; default 4 = the generic
      // filter kernel m4: alphamix -1.5%; m1 scenes +0.3%)
      ::cuBQL::shrinkingRayQuery::twoLevel::forEachPrim
          (enterBlas,leaveBlas,intersectPrim,model->bvh,ray,false,
           ((BARNEY_W9D_CUBQL >> mode) & 1) != 0);

      if (traverseOnly) {
        HitRecord h;
        h.primID = acceptedSBT ? accepted.primID : -1;
        h.geomID = accepted.geomID;
        h.instID = accepted.instID;
        h.tMax   = accepted.tMax;
        h.triangleBarycentrics = accepted.triangleBarycentrics;
        hitRecords[splitRayIdx] = h;
        return;
      }

      if (acceptedSBT && acceptedSBT->ch) {
        current = accepted;
        this->geomData = (acceptedSBT+1);
        // Restore currentInstance for closestHit transform calls:
        // leaveBlas() zeroed it, but closestHit needs it for
        // object-to-world space transforms.
        this->currentInstance = model->instanceRecords + accepted.instID;
        acceptedSBT->ch(*this);
      }
    }
    
    inline __device__
    vec3f TraceInterface::transformNormalFromObjectToWorldSpace(vec3f v) const
    {
      return xfmVector(currentInstance->worldToObjectXfm.l.transposed(),
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformPointFromObjectToWorldSpace(vec3f v) const
    { 
      return xfmPoint(currentInstance->objectToWorldXfm,
                      (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformVectorFromObjectToWorldSpace(vec3f v) const
    { 
      return xfmVector(currentInstance->objectToWorldXfm.l,
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformNormalFromWorldToObjectSpace(vec3f v) const
    {
      return xfmVector(currentInstance->objectToWorldXfm.l.transposed(),
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformPointFromWorldToObjectSpace(vec3f v) const
    { 
      return xfmPoint(currentInstance->worldToObjectXfm,
                      (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformVectorFromWorldToObjectSpace(vec3f v) const
    { 
      return xfmVector(currentInstance->worldToObjectXfm.l,
                       (const owl::common::vec3f &)v);
    }
    
  }
}

/* Traverse-only kernels (modes 1,3) are latency bound: occupancy is
   limited by registers, not memory bandwidth, so they get minimum-blocks
   launch bounds (blocks are 16x16=256 threads) that cap their register
   count. Tuned on GB200: the triangles-only kernel (m3) is fastest at 4
   blocks/SM (64 regs, -14% vs uncapped); the user-geometry kernel (m1)
   at 3 (80 regs; at 64 it spills). 0 = compiler's choice. Mode 4 is
   exempt: it calls the register-heavy coverage filter, which a capped
   kernel cannot call. */
#ifndef BARNEY_TRAVERSE_MIN_BLOCKS_TRI
# define BARNEY_TRAVERSE_MIN_BLOCKS_TRI 32
#endif
#ifndef BARNEY_TRAVERSE_MIN_BLOCKS_USER
# define BARNEY_TRAVERSE_MIN_BLOCKS_USER 3
#endif
#if BARNEY_TRAVERSE_MIN_BLOCKS_TRI > 0
# define RTC_CUDA_TRAVERSE_BOUNDS_TRI __launch_bounds__(rtc::tri::BLOCK,BARNEY_TRAVERSE_MIN_BLOCKS_TRI)
#else
# define RTC_CUDA_TRAVERSE_BOUNDS_TRI
#endif
#if BARNEY_TRAVERSE_MIN_BLOCKS_USER > 0
# define RTC_CUDA_TRAVERSE_BOUNDS_USER __launch_bounds__(256,BARNEY_TRAVERSE_MIN_BLOCKS_USER)
#else
# define RTC_CUDA_TRAVERSE_BOUNDS_USER
#endif

/* triangles-only resolve kernel (m8): no indirect calls, so it can be
   register-capped (blocks of 256) */
#ifndef BARNEY_RESOLVE_MIN_BLOCKS
# define BARNEY_RESOLVE_MIN_BLOCKS 4
#endif
#ifndef BARNEY_RESOLVE_BLOCK
# define BARNEY_RESOLVE_BLOCK 256
#endif
#define RTC_CUDA_RESOLVE_BOUNDS_TRI __launch_bounds__(BARNEY_RESOLVE_BLOCK,BARNEY_RESOLVE_MIN_BLOCKS)
/* user-geometry resolve kernel (m15): optional register cap */
#ifndef BARNEY_RESOLVE_USER_MIN_BLOCKS
# define BARNEY_RESOLVE_USER_MIN_BLOCKS 0
#endif
#if BARNEY_RESOLVE_USER_MIN_BLOCKS > 0
# define RTC_CUDA_RESOLVE_BOUNDS_USER __launch_bounds__(BARNEY_RESOLVE_BLOCK,BARNEY_RESOLVE_USER_MIN_BLOCKS)
#else
# define RTC_CUDA_RESOLVE_BOUNDS_USER __launch_bounds__(BARNEY_RESOLVE_BLOCK)
#endif
/* w9d: m15 block size per launch. m15 needs 164 registers (indirect
   calls, not capped): blocks of 256 fit once per SM (8 warps, 12.5%
   occupancy, latency bound: long_scoreboard 5 per issue); blocks of 128
   fit 3 times (12 warps, the register limit). The host picks 128 when
   the world has few user-geometry types (Class::resolveUserBlock, see
   traceRays.cu); BARNEY_W9D_R128 0 = always BARNEY_RESOLVE_BLOCK */
#ifndef BARNEY_W9D_R128
# define BARNEY_W9D_R128 1
#endif
#if BARNEY_W9D_R128
# define RTC_W9D_RB(Class,h) (Class::resolveUserBlock(h) > 0               \
                              ? (rtc::tri::w9dGenBlock(3) > 0             \
                                 ? rtc::tri::w9dGenBlock(3)               \
                                 : Class::resolveUserBlock(h))            \
                              : BARNEY_RESOLVE_BLOCK)
#else
# define RTC_W9D_RB(Class,h) BARNEY_RESOLVE_BLOCK
#endif

/* filtering (m4) and volume (m5) kernels: optional register caps
   (0 = compiler's choice) */
#ifndef BARNEY_FILTER_MIN_BLOCKS
# define BARNEY_FILTER_MIN_BLOCKS 0
#endif
#ifndef BARNEY_VOLUME_MIN_BLOCKS
# define BARNEY_VOLUME_MIN_BLOCKS 0
#endif
/* AMR-volume kernel (m16): optional register cap (blocks of 256) */
#ifndef BARNEY_AMR_MIN_BLOCKS
# define BARNEY_AMR_MIN_BLOCKS 5
#endif
#if BARNEY_AMR_MIN_BLOCKS > 0
# define RTC_CUDA_AMR_BOUNDS __launch_bounds__(256,BARNEY_AMR_MIN_BLOCKS)
#else
# define RTC_CUDA_AMR_BOUNDS
#endif
/* its resolve kernel (m17) */
#ifndef BARNEY_AMR_RESOLVE_MIN_BLOCKS
# define BARNEY_AMR_RESOLVE_MIN_BLOCKS 0
#endif
#if BARNEY_AMR_RESOLVE_MIN_BLOCKS > 0
# define RTC_CUDA_AMR_RESOLVE_BOUNDS __launch_bounds__(BARNEY_RESOLVE_BLOCK,BARNEY_AMR_RESOLVE_MIN_BLOCKS)
#else
# define RTC_CUDA_AMR_RESOLVE_BOUNDS __launch_bounds__(BARNEY_RESOLVE_BLOCK)
#endif
#if BARNEY_FILTER_MIN_BLOCKS > 0
# define RTC_CUDA_FILTER_BOUNDS __launch_bounds__(256,BARNEY_FILTER_MIN_BLOCKS)
#else
# define RTC_CUDA_FILTER_BOUNDS
#endif
#if BARNEY_VOLUME_MIN_BLOCKS > 0
# define RTC_CUDA_VOLUME_BOUNDS __launch_bounds__(256,BARNEY_VOLUME_MIN_BLOCKS)
#else
# define RTC_CUDA_VOLUME_BOUNDS
#endif

/* one kernel per trace mode; the mode is a literal so the inlined
   traceRay() folds the other modes' paths (and their calls) away */
/* BARNEY_TRI_SMEM_SPILL: ptxas spills the triangles-only kernels'
   registers to shared memory instead of local memory (CUDA 13
   .pragma "enable_smem_spilling"), for register caps below 64 */
#ifndef BARNEY_TRI_SMEM_SPILL
# define BARNEY_TRI_SMEM_SPILL 0
#endif
#if BARNEY_TRI_SMEM_SPILL
# define RTC_TRI_SPILL_PRAGMA(M)                                \
  if constexpr (M == 3) asm volatile(".pragma \"enable_smem_spilling\";");
#else
# define RTC_TRI_SPILL_PRAGMA(M)
#endif
#if RTC_DEVICE_CODE && BARNEY_W3B_LPT
/* w3b: m3 measures each warp's cost (clock cycles, max over the warp)
   into g_ctl.cost[chunk] and adds it to *g_ctl.sum. All state comes
   from the __constant__ g_ctl (see ProgramInterface.h) */
# if BARNEY_W4B_PDL
/* w4b: let a PDL-launched shade start once every m3 block is resident */
#  define RTC_W4B_TRIGGER(M)                                    \
  if constexpr (M == 3 || M == 19) asm volatile("griddepcontrol.launch_dependents;");
/* w4b: publish this block's (= warp's) queue chunk for the shade:
   __syncwarp orders the lanes' hit-record stores before lane 0's
   st.release (MEMBAR.ALL.GPU, no L1 invalidate; a __threadfence is
   MEMBAR.SC + CCTL.IVALL and flushes the SM's L1 under the other m3
   warps) */
#  define RTC_W4B_PUBLISH(M)                                    \
  if constexpr (M == 3 || M == 19) {                                       \
    uint32_t *_d = rtc::w3b::ctlK<(M == 19 ? 2 : 0)>().done;                        \
    if (_d) {                                                   \
      __syncwarp();                                             \
      if ((threadIdx.x & 31) == 0) {                            \
        const unsigned _b                                       \
          = rtc::w3b::chunkOf<(M == 19 ? 2 : 0)>(blockIdx.x,gridDim.x);            \
        /* tagged pointer: slot = dispatch index, else completion */ \
        const bool _disp = ((uintptr_t)_d & 1u) != 0;           \
        _d = (uint32_t *)((uintptr_t)_d & ~(uintptr_t)1);       \
        const unsigned _s = _disp ? blockIdx.x : atomicAdd(_d,1u); \
        asm volatile("st.release.gpu.global.u32 [%0], %1;"      \
                     :: "l"(_d+4+_s), "r"(_b+1u) : "memory");   \
      }                                                         \
    }                                                           \
  }
# else
#  define RTC_W4B_TRIGGER(M)
#  define RTC_W4B_PUBLISH(M)
# endif
# define RTC_W3B_PRO(M)                                         \
  RTC_W4B_TRIGGER(M)                                            \
  unsigned _w3bT0 = 0;                                          \
  if constexpr (M == 3 || M == 19) _w3bT0 = (unsigned)clock();
# define RTC_W3B_EPI(M)                                         \
  if constexpr (M == 3 || M == 19) {                                       \
    uint32_t *_c = rtc::w3b::ctlK<(M == 19 ? 2 : 0)>().cost;                        \
    if (_c) {                                                   \
      unsigned _dt = (unsigned)clock() - _w3bT0;                \
      const unsigned _m = __activemask();                       \
      _dt = __reduce_max_sync(_m,_dt);                          \
      if ((int)(threadIdx.x & 31) == __ffs(_m)-1) {             \
        const unsigned _b                                       \
          = rtc::w3b::chunkOf<(M == 19 ? 2 : 0)>(blockIdx.x,gridDim.x);            \
        _c[_b] = _dt;                                           \
        atomicAdd(rtc::w3b::ctlK<(M == 19 ? 2 : 0)>().sum,(unsigned long long)_dt); \
      }                                                         \
    }                                                           \
  }                                                             \
  RTC_W4B_PUBLISH(M)
#else
# define RTC_W3B_PRO(M)
# define RTC_W3B_EPI(M)
#endif
#if RTC_DEVICE_CODE && BARNEY_W11B_TL
# define RTC_W11B_PRO const uint32_t _w11t0 = w11bNow();
# define RTC_W11B_EPI(tag) w11bRec(_w11t0,rtc::w3b::chunkOf<((tag) == 30 ? 1 : (tag) == 19 ? 2 : 0)>(tag == 30 ? blockIdx.x*rtc::tri::w9b::c_cfg[0] : blockIdx.x,tag == 30 ? gridDim.x*rtc::tri::w9b::c_cfg[0] : gridDim.x),tag);
#else
# define RTC_W11B_PRO
# define RTC_W11B_EPI(tag)
#endif
/* w11b GPDL (BARNEY_W11B_GPDL, default 1): the gen-0 m3 / m3q launch is a
   programmatic dependent of generateRays (which triggers at its start):
   its blocks become resident while generateRays drains and wait here for
   its completion (and memory flush). A no-op without the PDL launch. */
#ifndef BARNEY_W11B_GPDL
# define BARNEY_W11B_GPDL 0
#endif
/* w11b SPEC (BARNEY_W11B_SPEC, default 1, native/Context.cpp): the host
   enqueues the trace and shade of generation g+1 before it has read g+1's
   ray count, sized from the previous frame's count. The trace kernels
   need no change (rays past the true count are skipped by getRay; a
   launch too small still publishes every chunk); the shade compares the
   true count (launch params on the device) with its launch and exits
   when it does not fit, after consuming its slot, and the host then
   launches both again with the exact count. */
#if RTC_DEVICE_CODE && BARNEY_W11B_GPDL
# define RTC_W11B_GWAIT(M)                                      \
  if constexpr (M == 3) asm volatile("griddepcontrol.wait;" ::: "memory");
#else
# define RTC_W11B_GWAIT(M)
#endif
#if RTC_DEVICE_CODE
# define RTC_CUDA_TRACEKERNEL_M(name,Class,M,BOUNDS)            \
  __global__ BOUNDS                                             \
  void rtc_cuda_run_##name##_m##M(rtc::TraceInterface ti)       \
  {                                                             \
    RTC_TRI_SPILL_PRAGMA(M)                                     \
    RTC_W11B_GWAIT(M)                                           \
    RTC_W11B_PRO                                                \
    RTC_W3B_PRO(M)                                              \
    ti.traceMode = M;                                           \
    ti.qnWalk = 0; /* p4a: constant, folds the m3q branch */    \
    BN_AMR_WORK_BEGIN(M)                                        \
    Class::template runMode<M>(ti);                             \
    BN_AMR_WORK_END(M)                                          \
    RTC_W3B_EPI(M)                                              \
    RTC_W11B_EPI(M)                                             \
  }
#else
# define RTC_CUDA_TRACEKERNEL_M(name,Class,M,BOUNDS)            \
  __global__ BOUNDS                                             \
  void rtc_cuda_run_##name##_m##M(rtc::TraceInterface ti);
#endif
/* p4a: m3q = the m3 kernel walking the quantized node copies */
#if RTC_DEVICE_CODE
# define RTC_CUDA_TRACEKERNEL_Q(name,Class)                     \
  __global__ RTC_CUDA_TRAVERSE_BOUNDS_TRI                       \
  void rtc_cuda_run_##name##_m3q(rtc::TraceInterface ti)        \
  {                                                             \
    RTC_TRI_SPILL_PRAGMA(3)                                     \
    RTC_W11B_GWAIT(3)                                           \
    RTC_W11B_PRO                                                \
    RTC_W3B_PRO(3)                                              \
    ti.traceMode = 3;                                           \
    ti.qnWalk = 1;                                              \
    Class::run(ti);                                             \
    RTC_W3B_EPI(3)                                              \
    RTC_W11B_EPI(3)                                             \
  }
#else
# define RTC_CUDA_TRACEKERNEL_Q(name,Class)                     \
  __global__ RTC_CUDA_TRAVERSE_BOUNDS_TRI                       \
  void rtc_cuda_run_##name##_m3q(rtc::TraceInterface ti);
#endif
/* w5b/p5: m19q = m19 with qnWalk 1 (closest-hit walk on the 64-byte
   nodes, any-hit walk on the 128-byte nodes), m19qq = qnWalk 2 (both on
   the 64-byte nodes); see run(). (up_m6: these were m16/m16q/m16qq in
   m5/m6; modes 16-18 are now the AMR volume kernels) */
#if RTC_DEVICE_CODE
# define RTC_CUDA_TRACEKERNEL_Q19(name,Class,SUF,QW)            \
  __global__ RTC_CUDA_TRAVERSE_BOUNDS_TRI                       \
  void rtc_cuda_run_##name##_m19##SUF(rtc::TraceInterface ti)   \
  {                                                             \
    RTC_TRI_SPILL_PRAGMA(19)                                    \
    RTC_W11B_PRO                                                \
    RTC_W3B_PRO(19)                                             \
    ti.traceMode = 19;                                          \
    ti.qnWalk = QW;                                             \
    Class::run(ti);                                             \
    RTC_W3B_EPI(19)                                             \
    RTC_W11B_EPI(19)                                            \
  }
#else
# define RTC_CUDA_TRACEKERNEL_Q19(name,Class,SUF,QW)            \
  __global__ RTC_CUDA_TRAVERSE_BOUNDS_TRI                       \
  void rtc_cuda_run_##name##_m19##SUF(rtc::TraceInterface ti);
#endif
/* w9b: m3r / m3rq = the m3 / m3q kernel with coherent lane refill
   (W9bRefill.h): a warp walks BARNEY_W9B_S queue chunks; the w3b cost
   and the w4b publish cover each of them */
#ifndef BARNEY_W9B_REFILL
# define BARNEY_W9B_REFILL 1
#endif
#ifndef BARNEY_W9B_S
# define BARNEY_W9B_S 8
#endif
#if RTC_DEVICE_CODE && BARNEY_W3B_LPT && BARNEY_W4B_PDL
# define RTC_W9B_PUBLISH()                                      \
  {                                                             \
    uint32_t *_d = rtc::w3b::ctlK<1>().done;                        \
    if (_d && !BARNEY_W11B_DF) {                                \
      __syncwarp();                                             \
      if ((threadIdx.x & 31) < (unsigned)rtc::tri::w9b::c_cfg[0]) {    \
        const unsigned _p = blockIdx.x*rtc::tri::w9b::c_cfg[0] + (threadIdx.x & 31); \
        const unsigned _b                                       \
          = rtc::w3b::chunkOf<1>(_p,gridDim.x*rtc::tri::w9b::c_cfg[0]);   \
        const bool _disp = ((uintptr_t)_d & 1u) != 0;           \
        _d = (uint32_t *)((uintptr_t)_d & ~(uintptr_t)1);       \
        const unsigned _s = _disp ? _p : atomicAdd(_d,1u);      \
        asm volatile("st.release.gpu.global.u32 [%0], %1;"      \
                     :: "l"(_d+4+_s), "r"(_b+1u) : "memory");   \
      }                                                         \
    }                                                           \
  }
#else
# define RTC_W9B_PUBLISH()
#endif
#if RTC_DEVICE_CODE && BARNEY_W3B_LPT
# define RTC_W9B_EPI()                                          \
  {                                                             \
    uint32_t *_c = rtc::w3b::ctlK<1>().cost;                        \
    if (_c && !BARNEY_W11B_DF) {                                \
      unsigned _dt = (unsigned)clock() - _w3bT0;                \
      _dt = __reduce_max_sync(0xffffffffu,_dt);                 \
      if ((threadIdx.x & 31) < (unsigned)rtc::tri::w9b::c_cfg[0]) {    \
        const unsigned _b = rtc::w3b::chunkOf<1>                   \
          (blockIdx.x*rtc::tri::w9b::c_cfg[0] + (threadIdx.x & 31),    \
           gridDim.x*rtc::tri::w9b::c_cfg[0]);                         \
        _c[_b] = _dt;                                           \
        atomicAdd(rtc::w3b::ctlK<1>().sum,(unsigned long long)_dt); \
      }                                                         \
    }                                                           \
  }                                                             \
  RTC_W9B_PUBLISH()
#else
# define RTC_W9B_EPI()
#endif
/* w11a: minimum blocks per SM of the refill kernels m3r/m3rq (one warp
   per block; 32 = 64 registers as every triangle kernel, 28 = 72) */
#ifndef BARNEY_W11A_RMINB
# define BARNEY_W11A_RMINB BARNEY_TRAVERSE_MIN_BLOCKS_TRI
#endif
#if BARNEY_W11A_RMINB > 0
# define RTC_CUDA_REFILL_BOUNDS __launch_bounds__(rtc::tri::BLOCK,BARNEY_W11A_RMINB)
#else
# define RTC_CUDA_REFILL_BOUNDS
#endif
#if RTC_DEVICE_CODE && BARNEY_W9B_REFILL
# define RTC_CUDA_TRACEKERNEL_R(name,Class,QF,SUF)              \
  __global__ RTC_CUDA_REFILL_BOUNDS                             \
  void rtc_cuda_run_##name##_##SUF(rtc::TraceInterface ti)      \
  {                                                             \
    RTC_TRI_SPILL_PRAGMA(3)                                     \
    RTC_W11B_PRO                                                \
    RTC_W3B_PRO(3)                                              \
    ti.traceMode = 3;                                           \
    ti.qnWalk = QF ? 1 : 0;                                     \
    rtc::tri::traceRefill<Class,QF>(ti);                        \
    RTC_W9B_EPI()                                               \
    RTC_W11B_EPI(30)                                            \
  }
#else
# define RTC_CUDA_TRACEKERNEL_R(name,Class,QF,SUF)              \
  __global__ RTC_CUDA_REFILL_BOUNDS                             \
  void rtc_cuda_run_##name##_##SUF(rtc::TraceInterface ti);
#endif
/* mode 6: tensor-core packet kernel; 1D launch so that a warp is 32
   consecutive rays of the queue (Class::getRay supplies them) */
#if RTC_DEVICE_CODE
# define RTC_CUDA_TCKERNEL(name,Class)                          \
  __global__ __launch_bounds__(32*rtc::tc::WARPS)               \
  void rtc_cuda_run_##name##_m6(rtc::TraceInterface ti)         \
  {                                                             \
    ti.traceMode = 6;                                           \
    rtc::tc::traceKernel<Class>(ti);                            \
  }
#else
# define RTC_CUDA_TCKERNEL(name,Class)                          \
  __global__ __launch_bounds__(32*rtc::tc::WARPS)               \
  void rtc_cuda_run_##name##_m6(rtc::TraceInterface ti);
#endif
/* mode 8: triangles-only resolve, straight from the hit record
   (Class::resolveTriangles), no TraceInterface state */
#if RTC_DEVICE_CODE
# define RTC_CUDA_RESOLVEKERNEL(name,Class)                     \
  __global__ RTC_CUDA_RESOLVE_BOUNDS_TRI                        \
  void rtc_cuda_run_##name##_m8(rtc::TraceInterface ti)         \
  { Class::resolveTriangles(ti); }
#else
# define RTC_CUDA_RESOLVEKERNEL(name,Class)                     \
  __global__ RTC_CUDA_RESOLVE_BOUNDS_TRI                        \
  void rtc_cuda_run_##name##_m8(rtc::TraceInterface ti);
#endif
/* latency-hiding triangles-only traversal (AsyncTri.h): K rays per
   thread, node fetches by cp.async into shared memory. Compiled with
   -DBARNEY_TRI_ASYNC_KERNELS=1, selected per launch by BARNEY_TRI_ASYNC=K
   (2 or 3; unset/0 = the m3 kernel). Slower than m3 on GB200 (round 13,
   tcrt/sol/RESULTS.md): the buffers shrink L1, which holds the hot nodes */
#ifndef BARNEY_TRI_ASYNC_KERNELS
# define BARNEY_TRI_ASYNC_KERNELS 0
#endif
#if RTC_DEVICE_CODE && !BARNEY_TRI_ASYNC_KERNELS
# define RTC_CUDA_TRIASYNC_KERNEL(name,Class,K)                 \
  __global__ void rtc_cuda_run_##name##_m3a##K(rtc::TraceInterface ti) {}
#elif RTC_DEVICE_CODE
# define RTC_CUDA_TRIASYNC_KERNEL(name,Class,K)                 \
  __global__ __launch_bounds__(rtc::tri::async::ABLOCK,BARNEY_TRI_ASYNC_MINB) \
  void rtc_cuda_run_##name##_m3a##K(rtc::TraceInterface ti)     \
  {                                                             \
    ti.traceMode = 3;                                           \
    rtc::tri::async::kernel<Class,K>(ti);                       \
  }
#else
# define RTC_CUDA_TRIASYNC_KERNEL(name,Class,K)                 \
  __global__ __launch_bounds__(rtc::tri::async::ABLOCK,BARNEY_TRI_ASYNC_MINB) \
  void rtc_cuda_run_##name##_m3a##K(rtc::TraceInterface ti);
#endif
#ifndef BARNEY_TRI_ASYNC_MINB
# define BARNEY_TRI_ASYNC_MINB 0
#endif
/* preferred shared-memory carveout (percent of the max) of the m3
   kernel; -1 = driver default (occupancy-maximizing: 32 blocks of 5 KB
   -> 164 KB shared, 92 KB L1). Env BARNEY_M3_CARVEOUT overrides. */
#ifndef BARNEY_TRI_CARVEOUT
# define BARNEY_TRI_CARVEOUT -1
#endif
/* w9d: 1D launch of the generic kernels (m1, m12: GB_USER; m4: GB_FILT;
   the m4/m5 resolve m2: GB_RES2) in 32-thread blocks instead of 256: a
   256-thread block holds its SM slot (registers) until its slowest warp
   ends, so with divergent ray costs the achieved occupancy was well
   below the register limit (m1: 17.4 of 24 warps/SM). The triangle
   kernels (m3/m9/m13) already use 32. Measured on top of the w9d
   prefetches (512x256): mixed -9.9%, tubes -11.3%, zoo -10.4%,
   alphamix -15.2% (block 64: -9.1/-10.6/-9.6/-14.0%, 128: -7.6/-8.7/-/-11.6%);
   m2 at 32: alphamix another -1.9%. 0 = the original 2D launch.
   Attribution (v_w9d attr.txt, all of m1/m12/m4/m2/m5 switched
   together): part of the gain is the 1D ray mapping itself, not the
   block size -- 2D 16x16 -> 1D 256 -> 1D 32: mixed 5.44 -> 5.28 -> 4.89
   ms (-2.9% then -7.3%), tubes 10.86 -> 10.46 -> 9.63 (-3.7%, -7.9%),
   alphamix 11.29 -> 10.69 -> 9.38 (-5.3%, -12.3%), volmix 14.76 ->
   13.82 -> 11.81 (-6.4%, -14.5%): roughly a third from the 1D mapping
   (consecutive ray IDs per block, as the triangle kernels), two thirds
   from the finer occupancy granularity.
   Env W9D_GB_USER / W9D_GB_FILT / W9D_GB_RES2 / W9D_RB override. */
#ifndef BARNEY_W9D_GB_USER
# define BARNEY_W9D_GB_USER 32
#endif
#ifndef BARNEY_W9D_GB_FILT
# define BARNEY_W9D_GB_FILT 32
#endif
#ifndef BARNEY_W9D_GB_RES2
# define BARNEY_W9D_GB_RES2 32
#endif
/* m5 (volume kernel, 112 regs): GB_VOL; 32: volume -9.6%, volmix
   -19.3% (64: -8.3% / -17.5%) on top of the rest of w9d */
#ifndef BARNEY_W9D_GB_VOL
# define BARNEY_W9D_GB_VOL 32
#endif
namespace BARNEY_NS { namespace rtc { namespace tri {
  /*! which: 0 = m1/m12, 1 = m4, 2 = m2 (resolve after m4/m5),
      3 = m15 block when the host picked the small block, 4 = m5 */
  inline int w9dGenBlock(int which)
  {
    static int v[5] = { -1, -1, -1, -1, -1 };
    if (v[0] < 0) {
      const char *e = getenv("W9D_GB_USER");
      v[0] = e ? atoi(e) : BARNEY_W9D_GB_USER;
      e = getenv("W9D_GB_FILT");
      v[1] = e ? atoi(e) : BARNEY_W9D_GB_FILT;
      e = getenv("W9D_GB_RES2");
      v[2] = e ? atoi(e) : BARNEY_W9D_GB_RES2;
      e = getenv("W9D_RB");
      v[3] = e ? atoi(e) : 0;
      e = getenv("W9D_GB_VOL");
      v[4] = e ? atoi(e) : BARNEY_W9D_GB_VOL;
    }
    return v[which];
  }
  /*! host: carveout for the m3 kernel (-1 = leave the default) */
  inline int m3Carveout()
  {
    static int c = -2;
    if (c == -2) {
      const char *e = getenv("BARNEY_M3_CARVEOUT");
      c = e ? atoi(e) : BARNEY_TRI_CARVEOUT;
    }
    return c;
  }
  /*! host (p4a, BARNEY_P4A_HYBRID 2): set by the last InstanceGroup
      build: every BLAS has a 64-byte quantized copy -> launch m3q.
      Process-global (one world per process in the bench / validation;
      a renderer with several worlds would carry it in the launch params) */
  inline bool &qnAll() { static bool f = false; return f; }
  /*! host (w9b, p7a): refill kernel per world, keyed by the world's
      accel handle (the InstanceGroup's device record): 1 = m3r (exactly
      one triangle instance with a 4-wide BVH: the walk starts in its
      BLAS), 2 = m3rq (and that BLAS has the 64-byte quantized copy);
      absent / 0 = no refill kernel. Set by InstanceGroup::buildAccel and
      looked up per launch with the launch's own accel, so an instanced
      world can never reach m3r (w9b had one process-global flag set by
      the last build) */
  inline std::map<const void *,int> &w9bWorlds()
  { static std::map<const void *,int> m; return m; }
  inline int w9bWorld(const void *accel)
  {
    const auto &m = w9bWorlds();
    const auto it = m.find(accel);
    return it == m.end() ? 0 : it->second;
  }
  /*! host (w9b): env BN_W9B=0 turns the refill kernels off, and with
      them w9b's quantized copy of every triangle BLAS (Group.cu): m5's
      kernel choice is restored */
  inline bool refillOn()
  {
    static int r = -1;
    if (r < 0) { const char *e = getenv("BN_W9B"); r = e ? atoi(e) : 1; }
    return r != 0;
  }
  /*! host (w5b): trace generation 'gen' with the m19 kernel (m3 +
      the any-hit walk for warps of shadow rays only). Generations >=
      BARNEY_W5B_GENMIN (env BN_W5B_GENMIN; default 2: on blobs the
      last generation is all shadow rays, while in gen 1 every warp
      mixes a pixel's shadow and bounce rays). Any choice is exact.
      Returns 0 = m3/m3q, 1 = m19, 2 = m19q, 3 = m19qq. With qnAll()
      (p4a: m3q for the other generations) BARNEY_W5B_QN (env BN_W5B_QN)
      picks: -1 = m3q (no any-hit kernel), 0 = m19 (128-byte nodes for
      both walks), 1 = m19q, 2 = m19qq */
#ifndef BARNEY_W5B_GENMIN
# define BARNEY_W5B_GENMIN 2
#endif
#ifndef BARNEY_W5B_QN
# define BARNEY_W5B_QN 2
#endif
  inline int w5bAnyKernel(int gen)
  {
#if BARNEY_W5B_SHADOW
    static int g = -1000, q = -1000;
    if (g == -1000) {
      const char *e = getenv("BN_W5B_GENMIN");
      g = e ? atoi(e) : BARNEY_W5B_GENMIN;
      const char *f = getenv("BN_W5B_QN");
      q = f ? atoi(f) : BARNEY_W5B_QN;
    }
    if (!(g >= 0 && gen >= g)) return 0;
    if (BARNEY_P4A_HYBRID == 2 && qnAll()) return q < 0 ? 0 : 1 + q;
    return 1;
#else
    return 0;
#endif
  }
  /*! host: BARNEY_TRI_ASYNC=K selects the async m3 kernel (0 = off) */
  inline int asyncK()
  {
    static int k = -1;
    if (k < 0) { const char *e = getenv("BARNEY_TRI_ASYNC"); k = e ? atoi(e) : 0; }
    return k;
  }
} } }
#define RTC_CUDA_TRACEKERNEL(name,Class)                        \
  RTC_CUDA_TRIASYNC_KERNEL(name,Class,1)                        \
  RTC_CUDA_TRIASYNC_KERNEL(name,Class,2)                        \
  RTC_CUDA_TRIASYNC_KERNEL(name,Class,3)                        \
  RTC_CUDA_TCKERNEL(name,Class)                                 \
  RTC_CUDA_TRACEKERNEL_M(name,Class,0,)                         \
  RTC_CUDA_TRACEKERNEL_M(name,Class,1,RTC_CUDA_TRAVERSE_BOUNDS_USER) \
  RTC_CUDA_TRACEKERNEL_M(name,Class,2,)                         \
  RTC_CUDA_TRACEKERNEL_M(name,Class,3,RTC_CUDA_TRAVERSE_BOUNDS_TRI) \
  RTC_CUDA_TRACEKERNEL_Q(name,Class)                            \
  RTC_CUDA_TRACEKERNEL_R(name,Class,false,m3r)                  \
  RTC_CUDA_TRACEKERNEL_R(name,Class,true,m3rq)                  \
  RTC_CUDA_TRACEKERNEL_M(name,Class,19,RTC_CUDA_TRAVERSE_BOUNDS_TRI) \
  RTC_CUDA_TRACEKERNEL_Q19(name,Class,q,1)                      \
  RTC_CUDA_TRACEKERNEL_Q19(name,Class,qq,2)                     \
  RTC_CUDA_TRACEKERNEL_M(name,Class,4,RTC_CUDA_FILTER_BOUNDS)   \
  RTC_CUDA_TRACEKERNEL_M(name,Class,5,RTC_CUDA_VOLUME_BOUNDS)   \
  RTC_CUDA_TRACEKERNEL_M(name,Class,7,RTC_CUDA_TRAVERSE_BOUNDS_TRI) \
  RTC_CUDA_TRACEKERNEL_M(name,Class,9,RTC_CUDA_TRAVERSE_BOUNDS_TRI) \
  RTC_CUDA_TRACEKERNEL_M(name,Class,12,RTC_CUDA_TRAVERSE_BOUNDS_USER) \
  RTC_CUDA_TRACEKERNEL_M(name,Class,13,__launch_bounds__(rtc::tri::BLOCK)) \
  RTC_CUDA_RESOLVEKERNEL(name,Class)                            \
  RTC_CUDA_TRACEKERNEL_M(name,Class,15,RTC_CUDA_RESOLVE_BOUNDS_USER) \
  RTC_CUDA_TRACEKERNEL_M(name,Class,16,RTC_CUDA_AMR_BOUNDS)    \
  RTC_CUDA_TRACEKERNEL_M(name,Class,17,RTC_CUDA_AMR_RESOLVE_BOUNDS) \
  RTC_CUDA_TRACEKERNEL_M(name,Class,18,RTC_CUDA_AMR_BOUNDS)

/* Class::splitTraceMode(h_lpData) is a host function deciding, per
   launch: 0 = legacy kernel (m0); 1 = split pair m1 + m2; 3 = split pair
   with the triangles-only traverse kernel, m3 + m2; 4 = split pair with
   the filtering traverse kernel (cut plane / coverage), m4 + m2; 5 = like
   4 plus macro-cell volumes, m5 + m2; 6 = tensor-core packet kernel for
   coherent rays in triangles-only worlds, m6 + m2 */
#if BARNEY_TRAV_STATS
# define BN_TRAV_STATS_REPORT(device)                                   \
  {                                                                     \
    unsigned long long h[4*32], s[4] = {0,0,0,0};                       \
    cudaStreamSynchronize(device->stream);                              \
    cudaMemcpyFromSymbol(h,::BARNEY_NS::rtc::g_travStats,sizeof(h));    \
    for (int i = 0; i < 4*32; i++) s[i/32] += h[i];                     \
    printf("TRAVSTATS rays %llu inner %llu leaves %llu tris %llu\n",   \
           s[0],s[1],s[2],s[3]);                                        \
    { unsigned long long o_[4];                                         \
      cudaMemcpyFromSymbol(o_,::BARNEY_NS::rtc::g_travOcc,sizeof(o_));  \
      if (o_[0]) printf("TRAVOCC rays %llu inner %llu leaves %llu tris %llu\n", \
                        o_[0],o_[1],o_[2],o_[3]);                       \
      memset(o_,0,sizeof(o_));                                          \
      cudaMemcpyToSymbol(::BARNEY_NS::rtc::g_travOcc,o_,sizeof(o_)); }  \
    memset(h,0,sizeof(h));                                              \
    cudaMemcpyToSymbol(::BARNEY_NS::rtc::g_travStats,h,sizeof(h));      \
    void *rs = 0;                                                       \
    cudaGetSymbolAddress(&rs,::BARNEY_NS::rtc::g_rayStat);              \
    const char *dump = getenv("BN_TRAV_DUMP");                          \
    static int dumpIdx = 0;                                             \
    const size_t nr = std::min((size_t)n,(size_t)rtc::BN_STAT_MAXRAYS); \
    if (dump) {                                                         \
      std::vector<uint16_t> buf(4*nr);                                  \
      for (int k = 0; k < 4; k++)                                       \
        cudaMemcpy(buf.data()+k*nr,(uint16_t*)rs+k*rtc::BN_STAT_MAXRAYS, \
                   nr*2,cudaMemcpyDeviceToHost);                        \
      char fn[1024]; snprintf(fn,sizeof(fn),"%s_%03d.bin",dump,dumpIdx); \
      FILE *f = fopen(fn,"wb");                                         \
      if (f) { uint64_t m = nr; fwrite(&m,8,1,f);                       \
               fwrite(buf.data(),2,4*nr,f); fclose(f); }                \
    }                                                                   \
    dumpIdx++;                                                          \
    cudaMemset(rs,0,sizeof(uint16_t)*4*rtc::BN_STAT_MAXRAYS);           \
  }
#else
# define BN_TRAV_STATS_REPORT(device)
#endif
#if BARNEY_AMR_STATS
# define BN_AMR_STATS_REPORT(device,n)                                  \
  {                                                                     \
    unsigned long long h[16];                                           \
    cudaStreamSynchronize(device->stream);                              \
    cudaMemcpyFromSymbol(h,::BARNEY_NS::rtc::g_amrStats,sizeof(h));     \
    printf("AMRSTATS probemiss %llu accepts %llu slots %zu vtests %llu ddacells %llu levelsWithData %llu samples %llu levels %llu fast %llu multi %llu lookups %llu | work %llu balance %.3f busy %.3f\n", \
           h[12],h[13],(size_t)(n),h[0],h[1],h[2],h[3],h[4],h[5],h[6],h[7],h[8], \
           h[9] ? double(h[8])/h[9] : 0., h[11] ? double(h[10])/h[11] : 0.); \
    memset(h,0,sizeof(h));                                              \
    cudaMemcpyToSymbol(::BARNEY_NS::rtc::g_amrStats,h,sizeof(h));       \
  }
#else
# define BN_AMR_STATS_REPORT(device,n)
#endif
#if BARNEY_TRAV_PATHDUMP
# define BN_PATH_PREPARE()                                              \
  {                                                                     \
    static uint32_t *pdBuf = 0;                                         \
    if (!pdBuf) {                                                       \
      cudaMalloc((void**)&pdBuf,(size_t)rtc::BN_PD_RAYS*rtc::BN_PD_LEN*4); \
      cudaMemcpyToSymbol(::BARNEY_NS::rtc::g_pathBuf,&pdBuf,sizeof(pdBuf)); \
    }                                                                   \
  }
# define BN_PATH_REPORT(device)                                         \
  {                                                                     \
    cudaStreamSynchronize(device->stream);                              \
    static int pdIdx = 0;                                               \
    const char *pd = getenv("BN_PATH_DUMP");                            \
    const int pdFirst = getenv("BN_PATH_DUMP_FIRST")                    \
      ? atoi(getenv("BN_PATH_DUMP_FIRST")) : 0;                         \
    if (pd && pdIdx >= pdFirst && pdIdx < pdFirst+3) {                  \
      std::vector<uint32_t> len(rtc::BN_PD_RAYS);                       \
      std::vector<uint32_t> buf((size_t)rtc::BN_PD_RAYS*rtc::BN_PD_LEN); \
      cudaMemcpyFromSymbol(len.data(),::BARNEY_NS::rtc::g_pathLen,len.size()*4); \
      uint32_t *db = 0;                                                 \
      cudaMemcpyFromSymbol(&db,::BARNEY_NS::rtc::g_pathBuf,sizeof(db)); \
      cudaMemcpy(buf.data(),db,buf.size()*4,cudaMemcpyDeviceToHost);    \
      char fn[1024]; snprintf(fn,sizeof(fn),"%s_%03d.bin",pd,pdIdx);    \
      FILE *f = fopen(fn,"wb");                                         \
      if (f) { uint32_t hd[2] = {rtc::BN_PD_RAYS,rtc::BN_PD_LEN};       \
               fwrite(hd,4,2,f); fwrite(len.data(),4,len.size(),f);     \
               fwrite(buf.data(),4,buf.size(),f); fclose(f); }          \
    }                                                                   \
    pdIdx++;                                                            \
    void *lp = 0; cudaGetSymbolAddress(&lp,::BARNEY_NS::rtc::g_pathLen); \
    cudaMemset(lp,0,sizeof(uint32_t)*rtc::BN_PD_RAYS);                  \
  }
#else
# define BN_PATH_PREPARE()
# define BN_PATH_REPORT(device)
#endif
#if BARNEY_W3B_LPT && defined(__CUDACC__)
namespace BARNEY_NS { namespace rtc { namespace w3b {
  /*! host: BN_W3B="genMask,k16" (defaults BARNEY_W3B_MASK,
      BARNEY_W3B_K16): generations (bit g) that run heavy-first; a
      chunk is heavy when its previous-launch cost > k16/16 x mean.
      genMask 0 = measure nothing, plain reverse order */
#ifndef BARNEY_W3B_MASK
# define BARNEY_W3B_MASK 1
#endif
#ifndef BARNEY_W3B_K16
# define BARNEY_W3B_K16 48
#endif
/* w11b: 8 (was 4): every measure frame and the frame after it re-upload
   the gen-0 Ctl and run the partition (HtoD copy + 2 kernels + memset
   between generateRays and the gen-0 trace); 8 halves that (w11b ab13:
   4.2M -0.5%, 125M -0.5% on top of SPEC) */
#ifndef BARNEY_W3B_PERIOD
# define BARNEY_W3B_PERIOD 8
#endif
  /*! c[2] = period: measure + rebuild the permutation on every
      period-th launch of a generation, reuse it in between */
  inline const int *cfg()
  {
    static int c[3] = {-1,-1,-1};
    if (c[0] < 0) {
      c[0] = BARNEY_W3B_MASK; c[1] = BARNEY_W3B_K16;
      c[2] = BARNEY_W3B_PERIOD;
      const char *e = getenv("BN_W3B");
      if (e) sscanf(e,"%d,%d,%d",&c[0],&c[1],&c[2]);
      if (c[2] < 1) c[2] = 1;
    }
    return c;
  }
  struct Heavy {
    const uint32_t *cost; const unsigned long long *sum;
    unsigned long long n16;
    __device__ __forceinline__ bool operator()(uint32_t i) const
    { return (unsigned long long)cost[i]*n16 > *sum; }
  };
  struct RevIdx {
    uint32_t n;
    __host__ __device__ uint32_t operator()(uint32_t i) const { return n-1u-i; }
  };
  struct HostState {
    uint32_t cap = 0;
    uint32_t *perm = 0, *cost[3] = {0,0,0};
    unsigned long long *sum = 0;
    int *numSel = 0;
    void *tmp = 0; size_t tmpBytes = 0;
    uint32_t nblk[3] = {0,0,0};
    /*! perm[g] valid for nblk[g] blocks (built from cost[g]) */
    uint32_t *gperm[3] = {0,0,0};
    uint32_t permN[3] = {0,0,0};
    uint32_t count[3] = {0,0,0};
    Ctl last[3]{}; bool lastSet[3] = {false,false,false};
  };
  /*! host, before an m3 launch of 'nblk' blocks: build the heavy-first
      permutation from the previous launch of this generation and point
      g_ctl at it (TU-local: g_ctl is static) */
  static void prepare(const void *dev, cudaStream_t s, int gen, uint32_t nblk,
                      uint32_t *done = 0, uint32_t ord = 0, int kind = 0)
  {
#if !BARNEY_W11B_CTL
    kind = 0;
#endif
    const bool fwd = (ord & 1u) != 0;
    static std::map<const void *,HostState> states;
    HostState &st = states[dev];
    const int *c = cfg();
    Ctl ctl{0,0,0,0,0,0};
#if BARNEY_W11B_DF
    if (kind == 1) {
      static std::map<const void *,uint32_t *> dynBuf;
      uint32_t *&db = dynBuf[dev];
      if (!db) { cudaMalloc(&db,4*sizeof(uint32_t)); cudaMemset(db,0,4*sizeof(uint32_t)); }
      ctl.dyn = db;
    }
#endif
    if (gen >= 0 && gen < 3 && ((c[0] >> gen) & 1) && nblk > 0) {
      if (nblk > st.cap) {
        if (st.perm) {
          cudaFree(st.perm); cudaFree(st.sum); cudaFree(st.numSel);
          cudaFree(st.tmp);
          for (int g=0;g<3;g++) { cudaFree(st.cost[g]); cudaFree(st.gperm[g]); }
        }
        st.cap = nblk + nblk/8;
        cudaMalloc(&st.perm,st.cap*sizeof(uint32_t));
        for (int g=0;g<3;g++) {
          cudaMalloc(&st.cost[g],st.cap*sizeof(uint32_t));
          cudaMalloc(&st.gperm[g],st.cap*sizeof(uint32_t));
          st.nblk[g] = 0; st.permN[g] = 0;
        }
        cudaMalloc(&st.sum,3*sizeof(unsigned long long));
        cudaMalloc(&st.numSel,sizeof(int));
        st.tmpBytes = 0;
        cub::DevicePartition::If(nullptr,st.tmpBytes,
                                 thrust::counting_iterator<uint32_t>(0),
                                 st.perm,st.numSel,(int)st.cap,
                                 Heavy{st.cost[0],st.sum,1ull},s);
        cudaMalloc(&st.tmp,st.tmpBytes);
      }
      const bool measure = (st.count[gen]++ % (uint32_t)c[2]) == 0
        || st.permN[gen] != nblk;
      if (!measure) {
        ctl.perm = st.gperm[gen];
      } else {
        if (st.nblk[gen] == nblk && c[1] > 0) {
          size_t tb = st.tmpBytes;
          /* heavy chunks first (queue order), the others after them in
             reverse queue order (cub writes the rejected ones reversed) */
          const Heavy hv{st.cost[gen],st.sum+gen,16ull*nblk/(unsigned)c[1]};
          if (fwd) {
            /* w4b: this generation's queue is already in reversed order
               (m3 dispatch order of the previous shade): partition the
               reversed sequence, so the heavy chunks come first and the
               others follow in FORWARD queue order */
            auto rin = thrust::make_transform_iterator
              (thrust::counting_iterator<uint32_t>(0),RevIdx{nblk});
            size_t need = 0;
            cub::DevicePartition::If(nullptr,need,rin,st.gperm[gen],
                                     st.numSel,(int)nblk,hv,s);
            if (need > st.tmpBytes) {
              cudaFree(st.tmp); cudaMalloc(&st.tmp,need); st.tmpBytes = need;
            }
            tb = st.tmpBytes;
            cub::DevicePartition::If(st.tmp,tb,rin,st.gperm[gen],
                                     st.numSel,(int)nblk,hv,s);
          } else
          cub::DevicePartition::If(st.tmp,tb,
                                   thrust::counting_iterator<uint32_t>(0),
                                   st.gperm[gen],st.numSel,(int)nblk,hv,s);
          ctl.perm = st.gperm[gen];
          st.permN[gen] = nblk;
        } else
          st.permN[gen] = 0;
        cudaMemsetAsync(st.sum+gen,0,sizeof(unsigned long long),s);
        ctl.cost = st.cost[gen];
        ctl.sum  = st.sum+gen;
        st.nblk[gen] = nblk;
      }
    }
    ctl.done = done;
    ctl.ord = ord;
    if (!st.lastSet[kind] || memcmp(&ctl,&st.last[kind],sizeof(ctl))) {
#if BARNEY_W11B_CTL
      if (kind == 1)
        cudaMemcpyToSymbolAsync(g_ctlR,&ctl,sizeof(ctl),0,
                                cudaMemcpyHostToDevice,s);
      else if (kind == 2)
        cudaMemcpyToSymbolAsync(g_ctl19,&ctl,sizeof(ctl),0,
                                cudaMemcpyHostToDevice,s);
      else
#endif
      cudaMemcpyToSymbolAsync(g_ctl,&ctl,sizeof(ctl),0,
                              cudaMemcpyHostToDevice,s);
      st.last[kind] = ctl; st.lastSet[kind] = true;
    }
  }
} } }
# if BARNEY_W4B_PDL
#  define RTC_W3B_PREPARE(Class,device,h_lpData,n,kind)                 \
  {                                                                     \
    const int _g = Class::traceGeneration(h_lpData);                    \
    const uint32_t _nc = (uint32_t)(n/rtc::tri::BLOCK);                 \
    uint32_t *_done = rtc::w4b::prepare(device->stream,_g,_nc,          \
      Class::deferResolve(h_lpData) && rtc::tri::BLOCK == 32);          \
    rtc::w3b::prepare(device,device->stream,_g,_nc,_done,               \
                      rtc::w4b::order(device->stream,_g),kind);         \
  }
# else
#  define RTC_W3B_PREPARE(Class,device,h_lpData,n,kind)                 \
  rtc::w3b::prepare(device,device->stream,                              \
                    Class::traceGeneration(h_lpData),                   \
                    (uint32_t)(n/rtc::tri::BLOCK),0,0,kind);
# endif
/* up_m6: an m3 launch outside the mode-3 path (mode 18's triangle pass):
   no cost measurement, no permutation, no w4b publishing. m3 reads
   g_ctl (perm/ord/cost/done) in every launch, so the state of the last
   mode-3 launch must not leak into it */
# if BARNEY_W4B_PDL
#  define RTC_W3B_RESET(device,n)                                       \
  {                                                                     \
    const uint32_t _nc = (uint32_t)(n/rtc::tri::BLOCK);                 \
    rtc::w4b::prepare(device->stream,-1,_nc,false);                     \
    rtc::w3b::prepare(device,device->stream,-1,_nc,nullptr,0u);         \
  }
# else
#  define RTC_W3B_RESET(device,n)                                       \
  rtc::w3b::prepare(device,device->stream,-1,(uint32_t)(n/rtc::tri::BLOCK));
# endif
#else
# define RTC_W3B_PREPARE(Class,device,h_lpData,n,kind)
# define RTC_W3B_RESET(device,n)
#endif
#if defined(__CUDACC__)
namespace BARNEY_NS { namespace rtc {
  /*! w11b GPDL: launch an m3 / m3q kernel, as a programmatic dependent
      of the previous kernel when pdl (gen 0: generateRays) and
      BARNEY_W11B_GPDL (env BN_W11B_GPDL=0 disables) */
  template<typename K>
  inline void w11bLaunch(K kern, unsigned nb, unsigned bs, cudaStream_t s,
                         TraceInterface &ti, bool pdl)
  {
#if BARNEY_W11B_GPDL
    static const bool on = []() {
      const char *e = getenv("BN_W11B_GPDL"); return !e || atoi(e) != 0; }();
    if (pdl && on && nb > 0) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(nb,1,1); lc.blockDim = dim3(bs,1,1);
      lc.dynamicSmemBytes = 0; lc.stream = s;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at[0].val.programmaticStreamSerializationAllowed = 1;
      lc.attrs = at; lc.numAttrs = 1;
      cudaLaunchKernelEx(&lc,kern,ti);
      return;
    }
#endif
    kern<<<nb,bs,0,s>>>(ti);
  }
} }
#endif
#if BARNEY_W11B_DF
/* w11b DF: chunk count to the refill kernel in ti.soupHits >> 1 */
# define W11B_DF_GRID(n,S)                                              \
  const unsigned _w9G = rtc::tri::w11bdf::grid((uint32_t)(n/rtc::tri::BLOCK),S); \
  const int _w9Soup = ti.soupHits;                                      \
  ti.soupHits = (_w9Soup & 1) | (int)((uint32_t)(n/rtc::tri::BLOCK) << 1);
# define W11B_DF_RESTORE() ti.soupHits = _w9Soup;
#else
# define W11B_DF_GRID(n,S)                                              \
  const unsigned _w9G = (unsigned)(n/rtc::tri::BLOCK/(S));
# define W11B_DF_RESTORE()
#endif
#if BARNEY_W11B_TL
# define W11B_BIND() w11bTLBind()
#else
# define W11B_BIND()
#endif
#define RTC_CUDA_TRACE_LAUNCH(name,Class,nb,bs,device,ti,h_lpData)     \
  {                                                                     \
    W11B_BIND();                                                        \
    const dim3 _nb{(unsigned)nb.x,(unsigned)nb.y,1u};                   \
    const dim3 _bs{(unsigned)bs.x,(unsigned)bs.y,1u};                   \
    const int _split = Class::splitTraceMode(h_lpData);                 \
    if (_split) {                                                       \
      const size_t n = (size_t)_nb.x*_bs.x*_nb.y*_bs.y;                 \
      ti.hitRecords = (rtc::TraceInterface::HitRecord *)                \
        device->getTraceScratch(n*sizeof(rtc::TraceInterface::HitRecord)); \
      ti.soupHits = (BARNEY_W8_SOUPHIT && Class::deferResolve(h_lpData)) ? 1 : 0; \
      if (_split == 6)                                                  \
        rtc_cuda_run_##name##_m6                                        \
          <<<(unsigned)(n/(32*rtc::tc::WARPS)),32*rtc::tc::WARPS,       \
          0,device->stream>>>(ti);                                      \
      else if (_split == 3 && rtc::tri::treelet::enabled()) {           \
        rtc::tri::treelet::launch<Class>(device,n,ti);                  \
      }                                                                 \
      else if (_split == 3) {                                           \
        BN_PATH_PREPARE();                                              \
        const int _k = rtc::tri::asyncK();                              \
        const int _ab = BARNEY_TRI_ASYNC_BLOCK;                         \
        if (_k == 1)                                                    \
          rtc_cuda_run_##name##_m3a1                                    \
            <<<(unsigned)((n+_ab-1)/_ab),_ab,0,device->stream>>>(ti);   \
        else if (_k == 2)                                               \
          rtc_cuda_run_##name##_m3a2                                    \
            <<<(unsigned)((n+2*_ab-1)/(2*_ab)),_ab,0,device->stream>>>(ti); \
        else if (_k == 3)                                               \
          rtc_cuda_run_##name##_m3a3                                    \
            <<<(unsigned)((n+3*_ab-1)/(3*_ab)),_ab,0,device->stream>>>(ti); \
        else {                                                          \
          if (rtc::tri::m3Carveout() >= 0)                              \
            cudaFuncSetAttribute(rtc_cuda_run_##name##_m3,              \
              cudaFuncAttributePreferredSharedMemoryCarveout,           \
              rtc::tri::m3Carveout());                                  \
          const int _w5b                                                \
            = rtc::tri::w5bAnyKernel(Class::traceGeneration(h_lpData)); \
          /* w9b/p7a: refill kernel (gen 1 by default, BARNEY_W9B_GENS; \
             m19 keeps gens >= 2) for single-instance worlds only */    \
          const int _w9W = (BARNEY_W9B_REFILL && _w5b == 0              \
                            && rtc::tri::refillOn())                    \
            ? rtc::tri::w9bWorld(Class::traceAccel(h_lpData)) : 0;      \
          const uint32_t _w9S = _w9W                                    \
            ? rtc::tri::w9b::pickS(Class::traceGeneration(h_lpData),    \
                                   (uint32_t)(n/rtc::tri::BLOCK),       \
                                   device->stream) : 0u;                \
          RTC_W3B_PREPARE(Class,device,h_lpData,n,                      \
                          (_w9S >= 1 ? 1 : _w5b ? 2 : 0))               \
          if (_w9S >= 1) {                                              \
            W11B_DF_GRID(n,_w9S)                                        \
            if (BARNEY_P4A_HYBRID == 2 && _w9W == 2)                    \
              rtc_cuda_run_##name##_m3rq                                \
                <<<_w9G,                                                \
                rtc::tri::BLOCK,0,device->stream>>>(ti);                \
            else                                                        \
              rtc_cuda_run_##name##_m3r                                 \
                <<<_w9G,                                                \
                rtc::tri::BLOCK,0,device->stream>>>(ti);                \
            W11B_DF_RESTORE()                                           \
          } else                                                        \
          if (_w5b == 1)                                                \
            rtc_cuda_run_##name##_m19                                   \
              <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,         \
              0,device->stream>>>(ti);                                  \
          else if (_w5b == 2)                                           \
            rtc_cuda_run_##name##_m19q                                  \
              <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,         \
              0,device->stream>>>(ti);                                  \
          else if (_w5b == 3)                                           \
            rtc_cuda_run_##name##_m19qq                                 \
              <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,         \
              0,device->stream>>>(ti);                                  \
          else if (BARNEY_P4A_HYBRID == 2 && rtc::tri::qnAll())         \
            rtc::w11bLaunch(rtc_cuda_run_##name##_m3q,                  \
              (unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,            \
              device->stream,ti,Class::traceGeneration(h_lpData) == 0); \
          else                                                          \
            rtc::w11bLaunch(rtc_cuda_run_##name##_m3,                   \
              (unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,            \
              device->stream,ti,Class::traceGeneration(h_lpData) == 0); \
        }                                                               \
        BN_TRAV_STATS_REPORT(device);                                   \
        BN_PATH_REPORT(device);                                         \
      }                                                                 \
      else if (_split == 7)                                             \
        rtc_cuda_run_##name##_m7                                        \
          <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,             \
          0,device->stream>>>(ti);                                      \
      else if (_split == 9)                                             \
        rtc_cuda_run_##name##_m9                                        \
          <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,             \
          0,device->stream>>>(ti);                                      \
      else if (_split == 12)                                            \
        { const int _gb = rtc::tri::w9dGenBlock(0);                    \
          if (_gb > 0) rtc_cuda_run_##name##_m12                          \
            <<<(unsigned)((n+_gb-1)/_gb),(unsigned)_gb,0,device->stream>>>(ti); \
          else rtc_cuda_run_##name##_m12<<<_nb,_bs,0,device->stream>>>(ti); } \
      else if (_split == 13)                                            \
        rtc_cuda_run_##name##_m13                                       \
          <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,             \
          0,device->stream>>>(ti);                                      \
      else if (_split == 4)                                             \
        { const int _gb = rtc::tri::w9dGenBlock(1);                    \
          if (_gb > 0) rtc_cuda_run_##name##_m4                          \
            <<<(unsigned)((n+_gb-1)/_gb),(unsigned)_gb,0,device->stream>>>(ti); \
          else rtc_cuda_run_##name##_m4<<<_nb,_bs,0,device->stream>>>(ti); } \
      else if (_split == 18) {                                          \
        /* AMR worlds with triangles: plain m3 for the triangles (skips \
           the volume instances; w3b order state reset: no stale perm), \
           then the volumes clipped to its hit (m18) */                 \
        RTC_W3B_RESET(device,n)                                         \
        rtc_cuda_run_##name##_m3                                        \
          <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,             \
          0,device->stream>>>(ti);                                      \
        rtc_cuda_run_##name##_m18<<<_nb,_bs,0,device->stream>>>(ti);    \
        BN_AMR_STATS_REPORT(device,n);                                  \
      }                                                                 \
      else if (_split == 16) {                                          \
        rtc_cuda_run_##name##_m16<<<_nb,_bs,0,device->stream>>>(ti);    \
        BN_AMR_STATS_REPORT(device,n);                                  \
      }                                                                 \
      else if (_split == 5)                                             \
        { const int _gb = rtc::tri::w9dGenBlock(4);                     \
          if (_gb > 0) rtc_cuda_run_##name##_m5                          \
            <<<(unsigned)((n+_gb-1)/_gb),(unsigned)_gb,0,device->stream>>>(ti); \
          else rtc_cuda_run_##name##_m5<<<_nb,_bs,0,device->stream>>>(ti); } \
      else                                                              \
        { const int _gb = rtc::tri::w9dGenBlock(0);                    \
          if (_gb > 0) rtc_cuda_run_##name##_m1                          \
            <<<(unsigned)((n+_gb-1)/_gb),(unsigned)_gb,0,device->stream>>>(ti); \
          else rtc_cuda_run_##name##_m1<<<_nb,_bs,0,device->stream>>>(ti); } \
      if (_split == 16 || _split == 18)                                 \
        rtc_cuda_run_##name##_m17                                       \
          <<<(unsigned)(n/BARNEY_RESOLVE_BLOCK),BARNEY_RESOLVE_BLOCK,   \
          0,device->stream>>>(ti);                                      \
      else if (_split == 1 || _split == 12)                             \
        rtc_cuda_run_##name##_m15                                       \
          <<<(unsigned)((n+RTC_W9D_RB(Class,h_lpData)-1)                \
                        /RTC_W9D_RB(Class,h_lpData)),                   \
          (unsigned)RTC_W9D_RB(Class,h_lpData),0,device->stream>>>(ti); \
      else if (_split == 3 || _split == 6 || _split == 7 || _split == 9 \
          || _split == 13) {                                            \
        if (!Class::deferResolve(h_lpData))                             \
        rtc_cuda_run_##name##_m8                                        \
          <<<(unsigned)(n/BARNEY_RESOLVE_BLOCK),BARNEY_RESOLVE_BLOCK,   \
          0,device->stream>>>(ti);                                      \
      }                                                                 \
      else                                                              \
        { const int _gb = rtc::tri::w9dGenBlock(2);                     \
          if (_gb > 0) rtc_cuda_run_##name##_m2                          \
            <<<(unsigned)((n+_gb-1)/_gb),(unsigned)_gb,0,device->stream>>>(ti); \
          else rtc_cuda_run_##name##_m2<<<_nb,_bs,0,device->stream>>>(ti); } \
    } else {                                                            \
      rtc_cuda_run_##name##_m0<<<_nb,_bs,0,device->stream>>>(ti);       \
    }                                                                   \
  }

#define RTC_EXPORT_TRACE2D(name,Class)                          \
  RTC_CUDA_TRACEKERNEL(name,Class)                              \
  void rtc_cuda_launch_##name(rtc::Device *device,              \
                              ::owl::common::vec2i dims,        \
                              const void *lpData,               \
                              const void *h_lpData)             \
  {                                                             \
    ::owl::common::vec2i bs(16,16);                             \
    ::owl::common::vec2i nb                                     \
        = ::owl::common::divRoundUp(dims,bs);                   \
    rtc::TraceInterface ti;                                     \
    ti.lpData = lpData;                                         \
    RTC_CUDA_TRACE_LAUNCH(name,Class,nb,bs,device,ti,h_lpData)  \
  }                                                             \
  


