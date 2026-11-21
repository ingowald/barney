// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Latency-hiding variant of the triangles-only traversal (mode 3).

   The lean kernel (traceTrianglesOnly) is latency-bound: every step's node
   load depends on the previous step's box test, so a warp waits a full L1/L2
   round trip per step, and with 32 warps/SM (register limit) the scheduler
   issues in only 52-65% of cycles (ncu, GB200).

   Here each thread walks K rays ("slots") round-robin. A slot's next BLAS
   item (4-wide node, or the first LEAF_TRIS triangles of a leaf) is copied
   with __pipeline_memcpy_async (cuda_pipeline.h, LDGSTS) into the
   slot's buffer in shared memory, and the
   thread processes the other slots while the copy is in flight;
   __pipeline_wait_prior(K-1) before a slot's step waits for that slot's copy
   only (one commit group per slot step, in slot order). The copy holds no
   registers while in flight, the buffer is [chunk][thread] (conflict-free
   reads; the global bank swizzle is undone by the copy), and per-ray state
   that is rarely touched (world-space ray, barycentrics, instance IDs,
   original tMax) lives in shared memory. The TLAS (a few nodes, L1-resident)
   is walked synchronously, inline, as in the m3 kernel. */

#ifndef BARNEY_TRI_ASYNC_SDEPTH
# define BARNEY_TRI_ASYNC_SDEPTH 12
#endif
#ifndef BARNEY_TRI_ASYNC_MINB
# define BARNEY_TRI_ASYNC_MINB 0
#endif
/* 1: cuda::memcpy_async + cuda::barrier (one cp.async.bulk per item,
   completion by mbarrier tx count) instead of 16-byte cp.async copies */
#ifndef BARNEY_TRI_ASYNC_BULK
# define BARNEY_TRI_ASYNC_BULK 0
#endif
// (<cuda/barrier> is included at global scope by TraceInterface.h)

/* threads per block of the async kernels (one warp by default; the TMA
   mode shares its hot-node cache between the warps of a block) */
#ifndef BARNEY_TRI_ASYNC_BLOCK
# define BARNEY_TRI_ASYNC_BLOCK 32
#endif
/* BARNEY_TRI_ASYNC_TMA (sm_100a): inner nodes below the hot set are fetched
   per warp with TMA tile::gather4 (cp.async.bulk.tensor.2d: 4 node rows per
   instruction, 128B swizzle) into a per-warp, per-slot 4 KB buffer, completed
   on an mbarrier; the first BARNEY_TRI_TMA_HOT nodes of the BLAS (the top
   levels: nodes are emitted level by level) are read from a per-block copy
   in shared memory (TMA reads bypass L1, which otherwise serves them).
   Leaves keep cp.async. The warp steps in lock-step so the gather can be
   collective. */
#ifndef BARNEY_TRI_ASYNC_TMA
# define BARNEY_TRI_ASYNC_TMA 0
#endif
#ifndef BARNEY_TRI_TMA_HOT
# define BARNEY_TRI_TMA_HOT 256
#endif

namespace tri {
  namespace async {
    enum { ABLOCK = BARNEY_TRI_ASYNC_BLOCK, AWARPS = BARNEY_TRI_ASYNC_BLOCK/32,
           HOT = BARNEY_TRI_TMA_HOT };
#if BARNEY_TRI_ASYNC_KERNELS
    static_assert(BARNEY_WIDE_SWZ == 2 && !BARNEY_WIDE_QUANT,
                  "async traversal assumes 16-byte swizzled full-precision nodes");
#endif
    enum { NCH = 7,                        // 16-byte chunks per slot buffer
           SDEPTH = BARNEY_TRI_ASYNC_SDEPTH,
           LDEPTH = 64 - BARNEY_TRI_ASYNC_SDEPTH,
           LEAF_TRIS = 2 };                // leaf triangles fetched async

    template<int K>
    struct Smem {
#if BARNEY_TRI_ASYNC_BULK
      // per thread contiguous (bulk copy target), 144-byte stride
      uint4    nb[K][ABLOCK][9];
#else
      uint4    buf[K][NCH][ABLOCK];
#endif
      uint2    stk[K][SDEPTH][ABLOCK];
      float    wo[K][3][ABLOCK], wd[K][3][ABLOCK], wr[K][3][ABLOCK]; // world ray
      float    bu[K][ABLOCK], bv[K][ABLOCK], t1[K][ABLOCK];
      int      bestInst[K][ABLOCK], instID[K][ABLOCK];
#if BARNEY_TRI_ASYNC_TMA
      alignas(1024) uint4 tb[K][AWARPS][32][8];   // gather4 targets, 128B swizzle
      alignas(16) uint32_t tidx[K][AWARPS][32];   // row -> node index
      alignas(8) uint64_t tbar[K][AWARPS];        // one mbarrier per slot and warp
      alignas(16) uint4 hot[HOT][8];              // first HOT nodes (raw)
#endif
    };

    /* async copies through CUDA's pipeline primitives (cuda_pipeline.h):
       one stage per slot step; __pipeline_memcpy_async of a 16-byte chunk
       = one cp.async, __pipeline_commit = commit_group,
       __pipeline_wait_prior(N) = wait_group N. (cuda::pipeline +
       cuda::memcpy_async generated a runtime-size copy loop per call:
       K=2 22 ms/frame instead of 5.2, round 15) */
    struct Pipe {};
    /* BARNEY_TRI_ASYNC_CP8: two 8-byte copies per chunk. The primitives
       issue 16-byte copies as cp.async.cg (L1 bypass) and smaller ones as
       cp.async.ca (L1-allocating) */
#ifndef BARNEY_TRI_ASYNC_CP8
# define BARNEY_TRI_ASYNC_CP8 1
#endif
    __device__ __forceinline__ void cp16(Pipe &, void *dst, const void *src)
    {
#if BARNEY_TRI_ASYNC_CP8
      __pipeline_memcpy_async(dst,src,8);
      __pipeline_memcpy_async((char *)dst+8,(const char *)src+8,8);
#else
      __pipeline_memcpy_async(dst,src,16);
#endif
    }
    __device__ __forceinline__ void commit(Pipe &)
    {
#if !BARNEY_TRI_ASYNC_BULK
      __pipeline_commit();
#endif
    }
    template<int N>
    __device__ __forceinline__ void waitGroup(Pipe &)
    { __pipeline_wait_prior(N); }

    struct Slot {
      vec3f o, d, rcp;          // object space of the current instance
      float tmax;
      uint32_t ref;             // pending BLAS item
      int sp, blasBase, bestPrim, ray;  // ray < 0: idle
      bool term;
      const WideNode4 *wn;
      const float4 *tv;
#if BARNEY_TRI_ASYNC_TMA
      const void *tmap;         // TMA tensor map of the BLAS (null: cp.async)
      int src;                  // node data in: 0 cp.async buffer, 1 TMA row, 2 hot
      int row;                  // TMA buffer row
#endif
    };

    __device__ __forceinline__ vec3f fixDir(vec3f d)
    {
      if (fabsf(d.x) < 1e-6f) d.x = 1e-6f;
      if (fabsf(d.y) < 1e-6f) d.y = 1e-6f;
      if (fabsf(d.z) < 1e-6f) d.z = 1e-6f;
      return d;
    }

#define BN_ASYNC_PUSH(Q,S,REF,DIST)                                     \
    {                                                                   \
      const uint2 _e = make_uint2((REF),__float_as_uint(DIST));         \
      if ((Q).sp < SDEPTH) { sm.stk[S][(Q).sp][tid] = _e; ++(Q).sp; }   \
      else if ((Q).sp < SDEPTH+LDEPTH) { l[S][(Q).sp-SDEPTH] = _e; ++(Q).sp; } \
    }

#if BARNEY_TRI_ASYNC_BULK
# define BN_CH(S,C)    sm.nb[S][tid][C]
# define BN_NODE(S,C)  sm.nb[S][tid][(C) ^ (q.ref & 7u)]
#else
# define BN_CH(S,C)    sm.buf[S][C][tid]
# if BARNEY_TRI_ASYNC_TMA
// chunk C of the slot's node: p = base, stride/xor per source (see issue)
#  define BN_NODE(S,C) nodeBase[((C) ^ nodeX) * nodeStride]
# else
#  define BN_NODE(S,C)  sm.buf[S][C][tid]
# endif
#endif
    template<typename Class, int K>
    __device__ __forceinline__ void kernel(TraceInterface &ti)
    {
      __shared__ Smem<K> sm;
      const int tid = threadIdx.x;
      Slot S[K];
      uint2 l[K][LDEPTH];
      Pipe pipe;
#if BARNEY_TRI_ASYNC_TMA
      const int warp = tid >> 5, lane = tid & 31;
      uint32_t tpend = 0, tphase = 0;     // per slot: gather in flight / parity
      bool tmaReq = false;                // this lane asked for a TMA row
      const void *hotBase = 0;
      {
        // the hot set: first HOT nodes of instance 0's BLAS (all blobs
        // instances share one); other BLASes gather everything
        rtc::AccelHandle a0 = 0; vec3f o_, d_; float t0_, t1_; bool tm_; int r_;
        Class::getRay(ti,0,a0,o_,d_,t0_,t1_,tm_,r_);
        const InstanceGroup::DeviceRecord *m0 = (const InstanceGroup::DeviceRecord *)a0;
        if (m0 && m0->instanceRecords) hotBase = m0->instanceRecords[0].group.wide4;
        if (hotBase)
          for (int i = tid; i < HOT*8; i += ABLOCK)
            sm.hot[i/8][i%8] = __ldg((const uint4 *)hotBase + i);
        if (lane == 0) {
#pragma unroll
          for (int s = 0; s < K; s++) cuda::ptx::mbarrier_init(&sm.tbar[s][warp],1);
          cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release,cuda::ptx::scope_cluster);
        }
        __syncthreads();
      }
      // warp-collective: gather the rows requested in this slot step
      auto tmaIssue = [&](Slot &q, int s) {
        unsigned mask = __ballot_sync(~0u,tmaReq);
        if (!mask) return;
        const int lead = __ffs(mask)-1;
        const unsigned long long ltm
          = __shfl_sync(~0u,(unsigned long long)(uintptr_t)q.tmap,lead);
        if (tmaReq && (uintptr_t)q.tmap != ltm) {
          // another BLAS than the leader's: per-lane cp.async instead
          const uintptr_t base = (uintptr_t)(q.wn + q.ref);
          const uint32_t  sw   = (q.ref & 7u) << 4;
#pragma unroll
          for (int c = 0; c < 7; c++)
            cp16(pipe,&sm.buf[s][c][tid],(const void *)(base | (sw ^ (c << 4))));
          q.src = 0; tmaReq = false;
        }
        mask = __ballot_sync(~0u,tmaReq);
        const int m  = __popc(mask);
        const int m4 = (m + 3) & ~3;
        if (tmaReq) {
          q.row = __popc(mask & ((1u << lane)-1));
          sm.tidx[s][warp][q.row] = q.ref;
        }
        __syncwarp();
        // pad the row list to whole gather4s (rows m..m4-1 repeat row 0)
        if (lane >= m && lane < m4) sm.tidx[s][warp][lane] = sm.tidx[s][warp][0];
        // the slot buffer was read through the generic proxy in this step;
        // order those reads before the async-proxy (TMA) writes that reuse it
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
        __syncwarp();
        // elect.sync: exactly one lane issues, so its operands go to uniform
        // registers without a waterfall loop around each UTMALDG
        if (cuda::ptx::elect_sync(~0u)) {
          cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_release,cuda::ptx::scope_cta,
                                               cuda::ptx::space_shared,&sm.tbar[s][warp],
                                               (uint32_t)m4*128);
#pragma unroll 1
          for (int g = 0; g < m4; g += 4) {
            const int4 v = *(const int4 *)&sm.tidx[s][warp][g];
            const int32_t c[5] = { 0, v.x, v.y, v.z, v.w };
            cuda::ptx::cp_async_bulk_tensor_tile_gather4(cuda::ptx::space_shared,cuda::ptx::space_global,
                                                         &sm.tb[s][warp][g][0],(const void *)ltm,c,
                                                         &sm.tbar[s][warp]);
          }
        }
        tpend |= 1u << s;
        tmaReq = false;
      };
#endif
#if BARNEY_TRI_ASYNC_BULK
      using Bar = cuda::barrier<cuda::thread_scope_block>;
# pragma nv_diag_suppress static_var_with_dynamic_init
      __shared__ Bar bar[K][ABLOCK];
      Bar::arrival_token tok[K];
# pragma unroll
      for (int s = 0; s < K; s++) init(&bar[s][tid],1);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif

      rtc::AccelHandle accel = 0;
      const InstanceGroup::DeviceRecord *model = 0;
      const Node *tlas = 0;
      const uint32_t *tlasPrimIDs = 0;

      /* the slot's ray is in the TLAS (blasBase < 0) with sp TLAS entries:
         walk the TLAS synchronously to the next instance and enter it
         (ref = its wide root, true), or finish the ray (false) */
      auto tlasWalk = [&](Slot &q, int s, uint64_t admin, bool havePending) -> bool {
        const vec3f o(sm.wo[s][0][tid],sm.wo[s][1][tid],sm.wo[s][2][tid]);
        const vec3f rcp(sm.wr[s][0][tid],sm.wr[s][1][tid],sm.wr[s][2][tid]);
        const vec3f ood = o * rcp;
        bool have = havePending;
        while (true) {
          if (!have) {
            // pop the nearest TLAS entry in front of tmax
            bool found = false;
            while (q.sp > 0) {
              --q.sp;
              const uint2 e = (q.sp < SDEPTH)
                ? sm.stk[s][q.sp][tid] : l[s][q.sp-SDEPTH];
              if (__uint_as_float(e.y) <= q.tmax) {
                admin = loadAdmin(tlas,e.x); found = true; break;
              }
            }
            if (!found) return false;
          }
          have = false;
          if (countOf(admin) != 0) {
            // instance leaf: enter its wide BLAS
            const uint32_t ofs = offsetOf(admin);
            const int id = tlasPrimIDs ? (int)tlasPrimIDs[ofs] : (int)ofs;
            const InstanceGroup::InstanceRecord *inst = model->instanceRecords + id;
            const vec3f wd(sm.wd[s][0][tid],sm.wd[s][1][tid],sm.wd[s][2][tid]);
            vec3f d = xfmVector(inst->worldToObjectXfm,wd);
            q.o = xfmPoint(inst->worldToObjectXfm,o);
            if (d.x == 0.f) d.x = 1e-20f;
            if (d.y == 0.f) d.y = 1e-20f;
            if (d.z == 0.f) d.z = 1e-20f;
            q.d = d;
            q.rcp = vec3f(1.f/d.x,1.f/d.y,1.f/d.z);
            q.wn = (const WideNode4 *)inst->group.wide4;
            q.tv = inst->group.triV;
#if BARNEY_TRI_ASYNC_TMA
            q.tmap = inst->group.wide4Tmap;
#endif
            sm.instID[s][tid] = id;
            q.blasBase = q.sp;
            q.ref = 0;
            return true;
          }
          const uint32_t c = offsetOf(admin);
          const float4 *np = (const float4 *)(tlas + c);
          const float4 a0 = __ldg(np+0), a1 = __ldg(np+1);
          const float4 b0 = __ldg(np+2), b1 = __ldg(np+3);
          float tinA, tinB;
          const bool hA = slab(a0,a1,rcp,ood,0.f,q.tmax,tinA);
          const bool hB = slab(b0,b1,rcp,ood,0.f,q.tmax,tinB);
          if (hA && hB) {
            const bool aFirst = tinA <= tinB;
            BN_ASYNC_PUSH(q,s,aFirst ? c+1 : c,aFirst ? tinB : tinA);
            admin = adminOf(aFirst ? a1 : b1); have = true;
          } else if (hA) {
            admin = adminOf(a1); have = true;
          } else if (hB) {
            admin = adminOf(b1); have = true;
          }
        }
      };
      auto finish = [&](Slot &q, int s) {
        TraceInterface::HitRecord h;
        h.primID = -1; h.geomID = 0; h.instID = -1;
        h.tMax = sm.t1[s][tid];
        h.triangleBarycentrics = vec2f(0.f);
        if (q.bestPrim >= 0) {
          const int bi = sm.bestInst[s][tid];
          const GeomGroup::Prim prim
            = model->instanceRecords[bi].group.prims[q.bestPrim];
          h.primID = prim.primID;
          h.geomID = prim.geomID;
          h.instID = bi;
          h.tMax   = q.tmax;
          h.triangleBarycentrics = vec2f(sm.bu[s][tid],sm.bv[s][tid]);
        }
        ti.hitRecords[q.ray] = h;
        q.ray = -1;
      };
      // start the copy of the slot's pending BLAS item into its buffer
      auto issue = [&](Slot &q, int s) {
#if BARNEY_TRI_ASYNC_BULK
        if (!(q.ref & WideNode4::LEAF)) {
          cuda::memcpy_async(&sm.nb[s][tid][0],(const void *)(q.wn + q.ref),
                             cuda::aligned_size_t<16>(128),bar[s][tid]);
        } else {
          const uint32_t ofs = q.ref & ((1u << WideNode4::OFS_BITS)-1);
          const uint32_t cnt = (q.ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
          cuda::memcpy_async(&sm.nb[s][tid][0],(const void *)(q.tv + 3*ofs),
                             cuda::aligned_size_t<16>(cnt > 1 ? 96 : 48),bar[s][tid]);
        }
        tok[s] = bar[s][tid].arrive();
#else
# if BARNEY_TRI_ASYNC_TMA
        q.src = 0;
        if (!(q.ref & WideNode4::LEAF)) {
          if (q.wn == hotBase && q.ref < (uint32_t)HOT) { q.src = 2; return; }
          if (q.tmap) { q.src = 1; tmaReq = true; return; }
        }
# endif
        if (!(q.ref & WideNode4::LEAF)) {
          const uintptr_t base = (uintptr_t)(q.wn + q.ref);
          const uint32_t  sw   = (q.ref & 7u) << 4;
#pragma unroll
          for (int c = 0; c < 7; c++)
            cp16(pipe,&sm.buf[s][c][tid],(const void *)(base | (sw ^ (c << 4))));
        } else {
          const uint32_t ofs = q.ref & ((1u << WideNode4::OFS_BITS)-1);
          const uint32_t cnt = (q.ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
          const uint4 *src = (const uint4 *)(q.tv + 3*ofs);
          cp16(pipe,&sm.buf[s][0][tid],src+0);
          cp16(pipe,&sm.buf[s][1][tid],src+1);
          cp16(pipe,&sm.buf[s][2][tid],src+2);
          if (cnt > 1) {
            cp16(pipe,&sm.buf[s][3][tid],src+3);
            cp16(pipe,&sm.buf[s][4][tid],src+4);
            cp16(pipe,&sm.buf[s][5][tid],src+5);
          }
        }
#endif
      };

      // ---- start: one ray per slot, warp-consecutive queue entries
#pragma unroll
      for (int s = 0; s < K; s++) {
        Slot &q = S[s];
        const int rayID = (blockIdx.x*K + s)*ABLOCK + tid;
        vec3f org, dir; float t0, t1; bool term; int rec;
        const bool valid
          = Class::getRay(ti,rayID,accel,org,dir,t0,t1,term,rec);
        model = (const InstanceGroup::DeviceRecord *)accel;
        q.ray = -1;
        if (valid) {
          q.ray = rec;
          sm.t1[s][tid] = t1;
          q.bestPrim = -1;
          if (model && model->instanceRecords) {
            tlas = model->bvh.nodes;
            tlasPrimIDs = model->bvh.primIDs;
            dir = fixDir(dir);
            sm.wo[s][0][tid] = org.x; sm.wo[s][1][tid] = org.y; sm.wo[s][2][tid] = org.z;
            sm.wd[s][0][tid] = dir.x; sm.wd[s][1][tid] = dir.y; sm.wd[s][2][tid] = dir.z;
            sm.wr[s][0][tid] = 1.f/dir.x; sm.wr[s][1][tid] = 1.f/dir.y;
            sm.wr[s][2][tid] = 1.f/dir.z;
            q.tmax = fminf(t1,3.402823466e38f);
            q.sp = 0; q.blasBase = -1; q.term = term;
            sm.bestInst[s][tid] = -1;
            if (tlasWalk(q,s,loadAdmin(tlas,0),true)) issue(q,s);
            else finish(q,s);
          } else {
            finish(q,s);
          }
        }
#if BARNEY_TRI_ASYNC_TMA
        tmaIssue(q,s);
#endif
        commit(pipe);
      }

      // ---- round-robin over the slots
      while (true) {
        bool any = false;
#pragma unroll
        for (int s = 0; s < K; s++) {
          Slot &q = S[s];
#if !BARNEY_TRI_ASYNC_BULK
          waitGroup<K-1>(pipe);
#endif
#if BARNEY_TRI_ASYNC_TMA
          if (tpend & (1u << s)) {
            while (!cuda::ptx::mbarrier_try_wait_parity(&sm.tbar[s][warp],(tphase >> s) & 1u)) {}
            tphase ^= 1u << s; tpend &= ~(1u << s);
          }
          const uint4 *nodeBase = &sm.buf[s][0][tid];
          uint32_t nodeX = 0, nodeStride = ABLOCK;
          if (q.ray >= 0 && q.src == 1) {
            nodeBase = &sm.tb[s][warp][q.row][0]; nodeX = (q.ref & 7u) ^ (q.row & 7); nodeStride = 1;
          } else if (q.ray >= 0 && q.src == 2) {
            nodeBase = &sm.hot[q.ref][0]; nodeX = q.ref & 7u; nodeStride = 1;
          }
          bool skipNext = false;
#endif
          if (q.ray >= 0) {
            any = true;
#if BARNEY_TRI_ASYNC_BULK
            bar[s][tid].wait(std::move(tok[s]));
#endif
            bool have = false;
            if (!(q.ref & WideNode4::LEAF)) {
              // BLAS inner node (4-wide)
              BN_TRAV_STAT(1);
              const float4 lx = *(const float4 *)&BN_NODE(s,0);
              const float4 ly = *(const float4 *)&BN_NODE(s,1);
              const float4 lz = *(const float4 *)&BN_NODE(s,2);
              const float4 hx = *(const float4 *)&BN_NODE(s,3);
              const float4 hy = *(const float4 *)&BN_NODE(s,4);
              const float4 hz = *(const float4 *)&BN_NODE(s,5);
              const uint4  rr = BN_NODE(s,6);
              const vec3f ood = q.o * q.rcp;
              const float INF = __int_as_float(0x7f800000);
              float dd[4];
              uint32_t rf[4] = { rr.x, rr.y, rr.z, rr.w };
              const float LX[4] = {lx.x,lx.y,lx.z,lx.w}, LY[4] = {ly.x,ly.y,ly.z,ly.w};
              const float LZ[4] = {lz.x,lz.y,lz.z,lz.w}, HX[4] = {hx.x,hx.y,hx.z,hx.w};
              const float HY[4] = {hy.x,hy.y,hy.z,hy.w}, HZ[4] = {hz.x,hz.y,hz.z,hz.w};
#pragma unroll
              for (int k = 0; k < 4; k++) {
                const float x0 = fmaf(LX[k],q.rcp.x,-ood.x), x1 = fmaf(HX[k],q.rcp.x,-ood.x);
                const float y0 = fmaf(LY[k],q.rcp.y,-ood.y), y1 = fmaf(HY[k],q.rcp.y,-ood.y);
                const float z0 = fmaf(LZ[k],q.rcp.z,-ood.z), z1 = fmaf(HZ[k],q.rcp.z,-ood.z);
                const float tin
                  = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),0.f));
                const float tout
                  = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),q.tmax));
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
                if (q.sp + 3 <= SDEPTH) {
                  uint2 *top = &sm.stk[s][q.sp + np][tid];
                  if (v1) top[-1*ABLOCK] = make_uint2(rf[1],__float_as_uint(dd[1]));
                  if (v2) top[-2*ABLOCK] = make_uint2(rf[2],__float_as_uint(dd[2]));
                  if (v3) top[-3*ABLOCK] = make_uint2(rf[3],__float_as_uint(dd[3]));
                  q.sp += np;
                } else {
                  if (v3) BN_ASYNC_PUSH(q,s,rf[3],dd[3]);
                  if (v2) BN_ASYNC_PUSH(q,s,rf[2],dd[2]);
                  if (v1) BN_ASYNC_PUSH(q,s,rf[1],dd[1]);
                }
                q.ref = rf[0];
                have = true;
              }
            } else {
              // BLAS leaf: the first LEAF_TRIS triangles are in the buffer
              BN_TRAV_STAT(2);
              const uint32_t ofs = q.ref & ((1u << WideNode4::OFS_BITS)-1);
              const uint32_t cnt = (q.ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
              for (uint32_t i = 0; i < cnt; i++) {
                float4 A, B, C;
                if (i < LEAF_TRIS) {
                  A = *(const float4 *)&BN_CH(s,3*i+0);
                  B = *(const float4 *)&BN_CH(s,3*i+1);
                  C = *(const float4 *)&BN_CH(s,3*i+2);
                } else {
                  const float4 *tp = q.tv + 3*(ofs+i);
                  A = __ldg(tp+0); B = __ldg(tp+1); C = __ldg(tp+2);
                }
                float t, u, v;
                if (intersectMTfast(A,B,C,q.o,q.d,0.f,q.tmax,t,u,v)) {
                  q.tmax = t;
                  q.bestPrim = (int)(ofs+i);
                  sm.bu[s][tid] = u; sm.bv[s][tid] = v;
                  sm.bestInst[s][tid] = sm.instID[s][tid];
                }
              }
#if BARNEY_TRI_ASYNC_TMA
              if (q.term && q.bestPrim >= 0) { finish(q,s); skipNext = true; }
#else
              if (q.term && q.bestPrim >= 0) { finish(q,s); commit(pipe); continue; }
#endif
            }
#if BARNEY_TRI_ASYNC_TMA
            if (!skipNext) {
#endif
            if (!have) {
              // pop the nearest BLAS entry in front of tmax
              while (q.sp > q.blasBase) {
                --q.sp;
                const uint2 e = (q.sp < SDEPTH)
                  ? sm.stk[s][q.sp][tid] : l[s][q.sp-SDEPTH];
                if (__uint_as_float(e.y) <= q.tmax) { q.ref = e.x; have = true; break; }
              }
              if (!have) {
                // BLAS done: back to the TLAS
                q.blasBase = -1;
                have = tlasWalk(q,s,0,false);
              }
            }
            if (have) issue(q,s);
            else finish(q,s);
#if BARNEY_TRI_ASYNC_TMA
            }
#endif
          }
#if BARNEY_TRI_ASYNC_TMA
          tmaIssue(q,s);
#endif
          commit(pipe);
        }
#if BARNEY_TRI_ASYNC_TMA
        if (!__any_sync(~0u,any)) break;   // lock-step: collectives need the whole warp
#else
        if (!any) break;
#endif
      }
    }
#undef BN_ASYNC_PUSH
#undef BN_CH
#undef BN_NODE
  }
}
