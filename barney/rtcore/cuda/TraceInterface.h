// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// #include <owl/owl.h>
#include "rtcore/cudaCommon/ComputeInterface.h"
#include "rtcore/cuda/TraceKernel.h"
#include "rtcore/cuda/Group.h"

#include "rtcore/cuda/ProgramInterface.h"
#include "rtcore/cudaCommon/Device.h"

#include <cuBQL/bvh.h>
#if defined(__CUDACC__)
# include <cuda_pipeline.h>
# include <cuda/barrier>
# include <cuda/ptx>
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
        return (det != 0.f) & (u >= 0.f) & (v >= 0.f) & (u+v <= 1.f)
          & (t > t0) & (t < t1);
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

      /*! traversal stack entry: x = node index (or leaf ref), y = entry
          distance (float bits). One 8-byte shared-memory access per
          push/pop; a thread's entries are BLOCK apart (no bank conflicts) */
      using StackEntry = uint2;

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

      __device__ __forceinline__ void cswap(float &da, uint32_t &ra,
                                            float &db, uint32_t &rb)
      {
        const bool s = db < da;
        const float    td = s ? db : da; db = s ? da : db; da = td;
        const uint32_t tr = s ? rb : ra; rb = s ? ra : rb; ra = tr;
      }

      /*! traverse one BLAS as a 4-wide BVH, from its root; the stack
          starts at 'spBase' (entries below belong to the TLAS). Returns
          true iff an occlusion-only ray found its hit. */
      /*! per-candidate hook: true = accept (modes 3/9: always) */
      struct NoFilter {
        __device__ __forceinline__
        bool operator()(int, uint32_t, float, float, float) const { return true; }
      };

      /*! walk one BLAS as a 4-wide BVH from its root; the stack starts
          at 'spBase' (entries below belong to the TLAS). Returns true iff
          an occlusion-only ray found its hit. s_my: this thread's column
          of the shared stack (entries BLOCK apart); deeper entries
          overflow to l_ent. tmax must be finite (empty child slots hold
          an all-+inf box, see k_collapseLevel). One loop body on purpose:
          factoring the step into a function made ptxas spill the node
          pointer again (local loads 8M -> 33M sectors, +2.5% frame). */
      /*! BATCH: batched leaf loads (BARNEY_WIDE_LEAF_BATCH); only the
          wide-only kernel (m3) uses them: in m7 (binary + wide paths) and
          m13 (per-hit filter) the extra registers cost more than they save */
      template<bool CUT, typename F, bool BATCH = true>
      __device__ __forceinline__
      bool traverseWide4(const CutTest &cut, const F &accept,
                         const WideNode *nodes, const float4 *triV,
                         const vec3f &o, const vec3f &d, float t0,
                         float &tmax, int &bestPrim,
                         int instID, vec2f &bary, bool terminateOnHit,
                         int spBase, StackEntry *s_my, StackEntry *l_ent)
      {
#if BARNEY_WIDE_WW
        // while-while traversal with a postponed leaf (Aila & Laine 2009):
        // a lane that reaches a leaf parks it and keeps walking inner
        // nodes; leaves run once every lane of the warp has one (or has
        // no inner node left), so the triangle tests run with more lanes
        // than in the one-node-per-iteration loop below
        {
          const vec3f rcp(1.f/d.x,1.f/d.y,1.f/d.z);
          const vec3f ood = o * rcp;
          const float INF = __int_as_float(0x7f800000);
          const uint32_t DONE = WideNode4::EMPTY;     // never a pushed ref
          int sp = spBase;
          auto pop = [&](float &dist) -> uint32_t {
            while (sp > spBase) {
              --sp;
              const StackEntry ent
                = (sp < SMEM_DEPTH) ? s_my[sp*BLOCK] : l_ent[sp-SMEM_DEPTH];
              if (__uint_as_float(ent.y) <= tmax) { dist = __uint_as_float(ent.y); return ent.x; }
            }
            return DONE;
          };
          uint32_t ref = 0, leaf = 0;
          float refDist = t0, leafDist = 0.f;
          while (ref != DONE || leaf) {
            // ---- inner nodes until this lane holds a leaf, while some lane does not
            while (ref != DONE && !(ref & WideNode4::LEAF)) {
              const WideChildren wc = loadWide(nodes,ref);
              uint32_t rf[4] = { wc.rr.x, wc.rr.y, wc.rr.z, wc.rr.w };
              const float LX[4] = {wc.lx.x,wc.lx.y,wc.lx.z,wc.lx.w}, LY[4] = {wc.ly.x,wc.ly.y,wc.ly.z,wc.ly.w};
              const float LZ[4] = {wc.lz.x,wc.lz.y,wc.lz.z,wc.lz.w}, HX[4] = {wc.hx.x,wc.hx.y,wc.hx.z,wc.hx.w};
              const float HY[4] = {wc.hy.x,wc.hy.y,wc.hy.z,wc.hy.w}, HZ[4] = {wc.hz.x,wc.hz.y,wc.hz.z,wc.hz.w};
              float dd[4];
#pragma unroll
              for (int k = 0; k < 4; k++) {
                const float x0 = fmaf(LX[k],rcp.x,-ood.x), x1 = fmaf(HX[k],rcp.x,-ood.x);
                const float y0 = fmaf(LY[k],rcp.y,-ood.y), y1 = fmaf(HY[k],rcp.y,-ood.y);
                const float z0 = fmaf(LZ[k],rcp.z,-ood.z), z1 = fmaf(HZ[k],rcp.z,-ood.z);
                const float tin
                  = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),t0));
                const float tout
                  = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),tmax));
                dd[k] = (tin <= tout) ? tin : INF;
              }
              cswap(dd[0],rf[0],dd[1],rf[1]);
              cswap(dd[2],rf[2],dd[3],rf[3]);
              cswap(dd[0],rf[0],dd[2],rf[2]);
              cswap(dd[1],rf[1],dd[3],rf[3]);
              cswap(dd[1],rf[1],dd[2],rf[2]);
              if (dd[0] != INF) {
                const bool v1 = dd[1] != INF, v2 = dd[2] != INF, v3 = dd[3] != INF;
                const int np = (int)v1 + (int)v2 + (int)v3;
                if (sp + 3 <= SMEM_DEPTH) {
                  StackEntry *top = s_my + (sp + np) * BLOCK;
                  if (v1) top[-1*BLOCK] = make_uint2(rf[1],__float_as_uint(dd[1]));
                  if (v2) top[-2*BLOCK] = make_uint2(rf[2],__float_as_uint(dd[2]));
                  if (v3) top[-3*BLOCK] = make_uint2(rf[3],__float_as_uint(dd[3]));
                  sp += np;
                } else {
#pragma unroll
                  for (int k = 3; k >= 1; k--) {
                    if (dd[k] == INF) continue;
                    const StackEntry ent = make_uint2(rf[k],__float_as_uint(dd[k]));
                    if (sp < SMEM_DEPTH) s_my[sp*BLOCK] = ent;
                    else if (sp < SMEM_DEPTH+LOCAL_DEPTH) l_ent[sp-SMEM_DEPTH] = ent;
                    else continue;
                    ++sp;
                  }
                }
                ref = rf[0]; refDist = dd[0];
              } else
                ref = pop(refDist);
              if (ref != DONE && (ref & WideNode4::LEAF) && !leaf) {
                leaf = ref; leafDist = refDist;
                ref = pop(refDist);
              }
              if (!__any_sync(__activemask(), leaf == 0)) break;
            }
            // ---- leaves: the parked one, then any leaf the walk is at
            while (leaf) {
              if (leafDist <= tmax) {
                const uint32_t ofs = leaf & ((1u << WideNode4::OFS_BITS)-1);
                const uint32_t cnt = (leaf & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
                const float4 *tp = triV + 3*ofs;
                for (uint32_t i = 0; i < cnt; i += 2) {
                  const float4 *q1 = tp + 3*min(i+1,cnt-1);
                  const float4 A0 = __ldg(tp+3*i), B0 = __ldg(tp+3*i+1), C0 = __ldg(tp+3*i+2);
                  const float4 A1 = __ldg(q1),     B1 = __ldg(q1+1),     C1 = __ldg(q1+2);
                  float t, u, v;
                  bool hit = intersectMTfast(A0,B0,C0,o,d,t0,tmax,t,u,v);
                  if constexpr (CUT) hit = hit && !cut.rejects(t);
                  if (hit && !accept(instID,ofs+i,t,u,v)) hit = false;
                  if (hit) { tmax = t; bestPrim = (int)(ofs+i); bary = vec2f(u,v); }
                  if (i+1 < cnt) {
                    hit = intersectMTfast(A1,B1,C1,o,d,t0,tmax,t,u,v);
                    if constexpr (CUT) hit = hit && !cut.rejects(t);
                    if (hit && !accept(instID,ofs+i+1,t,u,v)) hit = false;
                    if (hit) { tmax = t; bestPrim = (int)(ofs+i+1); bary = vec2f(u,v); }
                  }
                }
                if (terminateOnHit && bestPrim >= 0) return true;
              }
              leaf = 0;
              if (ref != DONE && (ref & WideNode4::LEAF)) {
                leaf = ref; leafDist = refDist;
                ref = pop(refDist);
              }
            }
          }
          return false;
        }
#endif
        const vec3f rcp(1.f/d.x,1.f/d.y,1.f/d.z);
        const vec3f ood = o * rcp;
        const float INF = __int_as_float(0x7f800000);
        int sp = spBase;
        uint32_t ref = 0;
#if BARNEY_WIDE_OCT
        uint32_t onx, ony, onz;
        wideOctOffsets(rcp.x,rcp.y,rcp.z,onx,ony,onz);
#endif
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
#elif BARNEY_WIDE_OCT
            const WideChildren wc = loadWideOct(nodes,ref,onx,ony,onz);
#else
            const WideChildren wc = loadWide(nodes,ref);
#endif
            const float4 lx = wc.lx, ly = wc.ly, lz = wc.lz;
            const float4 hx = wc.hx, hy = wc.hy, hz = wc.hz;
            const uint4  rr = wc.rr;
            uint32_t rf[4] = { rr.x, rr.y, rr.z, rr.w };
            const float LX[4] = {lx.x,lx.y,lx.z,lx.w}, LY[4] = {ly.x,ly.y,ly.z,ly.w};
            const float LZ[4] = {lz.x,lz.y,lz.z,lz.w}, HX[4] = {hx.x,hx.y,hx.z,hx.w};
            const float HY[4] = {hy.x,hy.y,hy.z,hy.w}, HZ[4] = {hz.x,hz.y,hz.z,hz.w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const float x0 = fmaf(LX[k],rcp.x,-ood.x), x1 = fmaf(HX[k],rcp.x,-ood.x);
              const float y0 = fmaf(LY[k],rcp.y,-ood.y), y1 = fmaf(HY[k],rcp.y,-ood.y);
              const float z0 = fmaf(LZ[k],rcp.z,-ood.z), z1 = fmaf(HZ[k],rcp.z,-ood.z);
#endif
#if BARNEY_WIDE_OCT && !BARNEY_WIDE_QUANT && !BARNEY_WIDE_SPEC && !BARNEY_WIDE_STALLTAG
              // x0/y0/z0 come from the near planes (octant-ordered load)
              const float tin  = fmaxf(fmaxf(x0,y0),fmaxf(z0,t0));
              const float tout = fminf(fminf(x1,y1),fminf(z1,tmax));
#else
              const float tin
                = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),t0));
              const float tout
                = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),tmax));
#endif
#if BARNEY_WIDE_QUANT
              dd[k] = (tin <= tout && rf[k] != WideNode4::EMPTY) ? tin : INF;
#else
              dd[k] = (tin <= tout) ? tin : INF;
#endif
            }
            cswap(dd[0],rf[0],dd[1],rf[1]);
            cswap(dd[2],rf[2],dd[3],rf[3]);
            cswap(dd[0],rf[0],dd[2],rf[2]);
            cswap(dd[1],rf[1],dd[3],rf[3]);
            cswap(dd[1],rf[1],dd[2],rf[2]);
            if (dd[0] != INF) {
              // push the other hits, farthest deepest. Sorted, so the hits
              // are a prefix of dd[1..3]: entry k goes to sp+np-k, no
              // branches unless the shared part of the stack could overflow
              const bool v1 = dd[1] != INF, v2 = dd[2] != INF, v3 = dd[3] != INF;
#if BARNEY_WIDE_LEAF_PAIR
              if (v1 && (rf[0] & rf[1] & WideNode4::LEAF)) {
                // both nearest hits are leaves: push only rf[3], rf[2]
#pragma unroll
                for (int k = 3; k >= 2; k--) {
                  if (dd[k] == INF) continue;
                  const StackEntry ent = make_uint2(rf[k],__float_as_uint(dd[k]));
                  if (sp < SMEM_DEPTH) s_my[sp*BLOCK] = ent;
                  else if (sp < SMEM_DEPTH+LOCAL_DEPTH) l_ent[sp-SMEM_DEPTH] = ent;
                  else continue;
                  ++sp;
                }
                ref = rf[0]; ref2 = rf[1]; dist2 = dd[1];
                continue;
              }
#endif
              const int np = (int)v1 + (int)v2 + (int)v3;
              if (sp + 3 <= SMEM_DEPTH) {
                StackEntry *top = s_my + (sp + np) * BLOCK;
                if (v1) top[-1*BLOCK] = make_uint2(rf[1],__float_as_uint(dd[1]));
                if (v2) top[-2*BLOCK] = make_uint2(rf[2],__float_as_uint(dd[2]));
                if (v3) top[-3*BLOCK] = make_uint2(rf[3],__float_as_uint(dd[3]));
                sp += np;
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
                  if (dd[k] == INF) continue;
                  const StackEntry ent = make_uint2(rf[k],__float_as_uint(dd[k]));
                  if (sp < SMEM_DEPTH) s_my[sp*BLOCK] = ent;
                  else if (sp < SMEM_DEPTH+LOCAL_DEPTH) l_ent[sp-SMEM_DEPTH] = ent;
                  else continue; // overflow (cannot happen for sane trees)
                  ++sp;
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
              if (dist2 <= tmax) {
                test(c0,c1,c2,oB);
                if (nB > 1) test(e0,e1,e2,oB+1);
                for (uint32_t i = 2; i < nB; i++)
                  test(__ldg(pB+3*i),__ldg(pB+3*i+1),__ldg(pB+3*i+2),oB+i);
              }
              if (terminateOnHit && bestPrim >= 0) { BN_SINK_OUT(); return true; }
              goto popNext;
            }
#endif
            const uint32_t ofs = ref & ((1u << WideNode4::OFS_BITS)-1);
            const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
            const float4 *tp = triV + 3*ofs;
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
#pragma unroll
              for (int j = 0; j < BARNEY_WIDE_LEAF_BATCH; j++) {
                if (i+j >= cnt) break;
                BN_TRAV_STAT(3);
                float t, u, v;
                bool hit = intersectMTfast(TA[j],TB[j],TC[j],o,d,t0,tmax,t,u,v);
                if constexpr (CUT) hit = hit && !cut.rejects(t);
                if (hit && !accept(instID,ofs+i+j,t,u,v)) hit = false;
                if (hit) {
                  tmax = t;
                  bestPrim = (int)(ofs+i+j);
                  bary = vec2f(u,v);
                }
              }
            }
            if constexpr (!(BATCH && std::is_same<F,NoFilter>::value))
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
              if (hit && !accept(instID,ofs+i,t,u,v)) hit = false;
              if (hit) {
                // (the caller sets bestInst when tmax shrank)
                tmax = t;
                bestPrim = (int)(ofs+i);
                bary = vec2f(u,v);
              }
            }
            if (terminateOnHit && bestPrim >= 0) { BN_SINK_OUT(); return true; }
          }
          // pop the nearest pending entry still in front of tmax
#if BARNEY_WIDE_LEAF_PAIR
        popNext:
#endif
          while (true) {
            if (sp == spBase) { BN_SINK_OUT(); return false; }
            --sp;
            const StackEntry ent
              = (sp < SMEM_DEPTH) ? s_my[sp*BLOCK] : l_ent[sp-SMEM_DEPTH];
            if (__uint_as_float(ent.y) <= tmax) { ref = ent.x; break; }
          }
#if BARNEY_WIDE_PREFETCH && BARNEY_WIDE_PF_POP
          // the entry now on top is the likely next pop: warm it while
          // the popped node's subtree is walked
          if (sp > spBase && sp-1 < SMEM_DEPTH)
            prefetchRef(nodes,triV,s_my[(sp-1)*BLOCK].x);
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
    }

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
                           const IntersectPrim &intersectPrim)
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

    template<bool WIDE_ONLY, bool CUT = false, typename F = tri::NoFilter>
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
                            const F &filter = F())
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
      StackEntry *s_my = &s_ent[0][threadIdx.x];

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
      int  sp = 0, blasBase = -1;
      uint64_t admin = loadAdmin(nodes,0);

      bool terminated = false;
      while (true) {
        // ---- descend inner nodes until a leaf or a dead end
        bool leaf = false;
        while (true) {
          if (countOf(admin) != 0) {
            if (blasBase >= 0) { leaf = true; break; }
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
              const bool done
                = traverseWide4<CUT,F,WIDE_ONLY>(cut,filter,(const WideNode *)inst->group.wide4,
                                     inst->group.triV,o,d,t0,tmax,
                                     bestPrim,instID,
                                     h.triangleBarycentrics,terminateOnHit,
                                     sp,s_my,l_ent);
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
            blasBase = sp;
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
            const StackEntry ent = make_uint2(farIdx,__float_as_uint(farT));
            if (sp < SMEM_DEPTH) {
              s_my[sp*BLOCK] = ent;
            } else if (sp < SMEM_DEPTH+LOCAL_DEPTH) {
              l_ent[sp-SMEM_DEPTH] = ent;
            } else {
              break; // stack overflow (cannot happen for sane trees): drop
            }
            ++sp;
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
          if (sp == blasBase) {
            nodes = tlasNodes;
            o = org; d = dir;
            rcp = vec3f(1.f/d.x,1.f/d.y,1.f/d.z);
            ood = o * rcp;
            blasBase = -1;
          }
          if (sp == 0) { done = true; break; }
          --sp;
          const StackEntry ent
            = (sp < SMEM_DEPTH) ? s_my[sp*BLOCK] : l_ent[sp-SMEM_DEPTH];
          const uint32_t idx = ent.x;
          if (__uint_as_float(ent.y) > tmax) continue;
          admin = loadAdmin(nodes,idx);
          break;
        }
        if (done) break;
      }

      if (bestPrim >= 0) {
        const GeomGroup::Prim prim
          = model->instanceRecords[bestInst].group.prims[bestPrim];
        h.primID = prim.primID;
        h.geomID = prim.geomID;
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
      if (mode == 3 || mode == 7 || mode == 9) {
#if BARNEY_TRI_TRAVERSE_V2
        __shared__ tri::StackEntry s_ent[tri::SMEM_DEPTH][tri::BLOCK];
        const int idx = getLaunchIndex().x + getLaunchDims().x * getLaunchIndex().y;
        if (mode == 3)
          traceTrianglesOnly<true>(_world,org,dir,t0,t1,hitRecords,idx,
                                   terminateOnHit,s_ent);
        else if (mode == 9)
          traceTrianglesOnly<true,true>(_world,org,dir,t0,t1,hitRecords,idx,
                                        terminateOnHit,s_ent,
                                        cutPlane);
        else
          traceTrianglesOnly<false>(_world,org,dir,t0,t1,hitRecords,idx,
                                    terminateOnHit,s_ent);
#else
        traceTrianglesOnly(_world,org,dir,t0,t1,hitRecords,
                           getLaunchIndex().x
                           + getLaunchDims().x * getLaunchIndex().y,
                           terminateOnHit);
#endif
        return;
      }
      const bool traverseOnly
        = (mode == 1 || mode == 3 || mode == 4 || mode == 5 || mode == 16 || mode == 18 || mode == 7
           || mode == 9 || mode == 12 || mode == 13);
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
                          float t, float u, float v) -> bool
        {
          const InstanceGroup::InstanceRecord *inst
            = model->instanceRecords + instID;
          const GeomGroup::DeviceRecord &group = inst->group;
          const GeomGroup::Prim prim = group.prims[primIdx];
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
                                       vec4f(0.f,0.f,0.f,-1e30f),filter);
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
                               ray,intersectPrim);
          ray.origin = so; ray.direction = sd;
          out_bvh.nodes = (cuBQL::bvh3f::Node *)tri::g_emptyBlas;
        }
#endif
      };
      auto leaveBlas = [this]() -> void {
        currentInstance = 0;
      };

      ::cuBQL::shrinkingRayQuery::twoLevel::forEachPrim
          (enterBlas,leaveBlas,intersectPrim,model->bvh,ray);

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
#if RTC_DEVICE_CODE
# define RTC_CUDA_TRACEKERNEL_M(name,Class,M,BOUNDS)            \
  __global__ BOUNDS                                             \
  void rtc_cuda_run_##name##_m##M(rtc::TraceInterface ti)       \
  {                                                             \
    RTC_TRI_SPILL_PRAGMA(M)                                     \
    ti.traceMode = M;                                           \
    BN_AMR_WORK_BEGIN(M)                                        \
    Class::template runMode<M>(ti);                             \
    BN_AMR_WORK_END(M)                                          \
  }
#else
# define RTC_CUDA_TRACEKERNEL_M(name,Class,M,BOUNDS)            \
  __global__ BOUNDS                                             \
  void rtc_cuda_run_##name##_m##M(rtc::TraceInterface ti);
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
namespace BARNEY_NS { namespace rtc { namespace tri {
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
#define RTC_CUDA_TRACE_LAUNCH(name,Class,nb,bs,device,ti,h_lpData)     \
  {                                                                     \
    const dim3 _nb{(unsigned)nb.x,(unsigned)nb.y,1u};                   \
    const dim3 _bs{(unsigned)bs.x,(unsigned)bs.y,1u};                   \
    const int _split = Class::splitTraceMode(h_lpData);                 \
    if (_split) {                                                       \
      const size_t n = (size_t)_nb.x*_bs.x*_nb.y*_bs.y;                 \
      ti.hitRecords = (rtc::TraceInterface::HitRecord *)                \
        device->getTraceScratch(n*sizeof(rtc::TraceInterface::HitRecord)); \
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
        else                                                            \
        rtc_cuda_run_##name##_m3                                        \
          <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,             \
          0,device->stream>>>(ti);                                      \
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
        rtc_cuda_run_##name##_m12<<<_nb,_bs,0,device->stream>>>(ti);    \
      else if (_split == 13)                                            \
        rtc_cuda_run_##name##_m13                                       \
          <<<(unsigned)(n/rtc::tri::BLOCK),rtc::tri::BLOCK,             \
          0,device->stream>>>(ti);                                      \
      else if (_split == 4)                                             \
        rtc_cuda_run_##name##_m4<<<_nb,_bs,0,device->stream>>>(ti);     \
      else if (_split == 18) {                                          \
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
        rtc_cuda_run_##name##_m5<<<_nb,_bs,0,device->stream>>>(ti);     \
      else                                                              \
        rtc_cuda_run_##name##_m1<<<_nb,_bs,0,device->stream>>>(ti);     \
      if (_split == 16 || _split == 18)                                 \
        rtc_cuda_run_##name##_m17                                       \
          <<<(unsigned)(n/BARNEY_RESOLVE_BLOCK),BARNEY_RESOLVE_BLOCK,   \
          0,device->stream>>>(ti);                                      \
      else if (_split == 1 || _split == 12)                             \
        rtc_cuda_run_##name##_m15                                       \
          <<<(unsigned)(n/BARNEY_RESOLVE_BLOCK),BARNEY_RESOLVE_BLOCK,   \
          0,device->stream>>>(ti);                                      \
      else if (_split == 3 || _split == 6 || _split == 7 || _split == 9 \
          || _split == 13)                                              \
        rtc_cuda_run_##name##_m8                                        \
          <<<(unsigned)(n/BARNEY_RESOLVE_BLOCK),BARNEY_RESOLVE_BLOCK,   \
          0,device->stream>>>(ti);                                      \
      else                                                              \
        rtc_cuda_run_##name##_m2<<<_nb,_bs,0,device->stream>>>(ti);     \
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
  


