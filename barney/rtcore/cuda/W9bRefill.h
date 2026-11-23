// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* w9b: coherent lane refill for the triangles-only trace kernel (m3).
   Included inside namespace rtc::tri of TraceInterface.h, after
   traverseWide4 (it repeats that walk with the m4 defaults: octant
   128-byte visit or the p4a 64-byte quantized visit, batched leaves,
   PF2 prefetch of the stack top).

   Each warp (= block, BLOCK == 32) owns BARNEY_W9B_S consecutive m3
   dispatch positions, i.e. S queue chunks of 32 rays (chunk ids from
   w3b::chunkOf, so the w2c/w3b/w4b orders are kept). The walk is one
   flat loop over node visits; at the loop head the warp votes on the
   lanes that still have a ray and, when fewer than BARNEY_W9B_K are
   busy, every idle lane writes its finished ray's hit record and takes
   the next unstarted ray of the warp's chunks (rank in the ballot = no
   atomics, no shuffles except one for the chunk id). Only for worlds
   of exactly one triangle instance with a wide BVH (host flag
   singleInst()): the walk starts in the BLAS, as the m3 path does when
   the TLAS root is that instance's leaf.
   p7a (port onto m5): the per-world flag is w9bWorld(accel) (looked up
   per launch with the launch's accel; see TraceInterface.h), the hit
   record carries the w8 soup slot as m5's m3, the leaf tie is w8's
   (A.w|B.w)&C.w, the visit has w9a's SATSEL/NOTMAX select, and the
   c_cfg upload is cached per device. */
#ifndef BARNEY_W9B_S
# define BARNEY_W9B_S 8
#endif
/* w11d: in the 64-byte (QN) visit, occlusion (shadow) lanes sort the
   children farthest entry first (as w5b's m19 (was m16) any-hit walk), closest-hit
   lanes nearest first: key fma(tin, +-1, sat(tin - min(tout,tmax))*2^127) */
#ifndef BARNEY_W11D_SHFAR
# define BARNEY_W11D_SHFAR 1
#endif
/* w11d: with SHFAR, occlusion lanes also take leaf children before
   inner children (key - 2^60 for a leaf) */
#ifndef BARNEY_W11D_SHLEAF
# define BARNEY_W11D_SHLEAF 0
#endif
/* p7a: as traceTrianglesOnly (defined there too, after this header) */
#ifndef BARNEY_W8_ONEGEOM
# define BARNEY_W8_ONEGEOM 1
#endif
#ifndef BARNEY_W9B_K
# define BARNEY_W9B_K 24
#endif
/* descend prefetch in the 128-byte walk: 1 inner targets, 3 + leaves */
#ifndef BARNEY_W9B_DPF
# define BARNEY_W9B_DPF 0
#endif
/* 1: S, K, LT are compile-time constants (env BN_W9B sets only the
   generation mask, minWarps and DPF) */
#ifndef BARNEY_W9B_CONST
# define BARNEY_W9B_CONST 1
#endif
#ifndef BARNEY_W9B_LT
# define BARNEY_W9B_LT 8
#endif
#ifndef BARNEY_W9B_GENS
# define BARNEY_W9B_GENS 2
#endif
/* the refill kernel is used only while it leaves at least this many
   warps (else S halves; S 1 = plain m3) */
#ifndef BARNEY_W9B_MINWARPS
# define BARNEY_W9B_MINWARPS 9472
#endif
/* w11a: POPV 1 = an inner visit whose children all miss takes the stack
   top (read with the node loads) without the separate pop loop (the
   loop stays for culled tops and the local-memory part of the stack);
   OODRE 1 = the QN visit recomputes o*rcp (3 FMUL) instead of keeping
   ood live across the loop (it spilled: 3 LDL per visit) */
#ifndef BARNEY_W11A_POPV
# define BARNEY_W11A_POPV 0
#endif
/* w11a: POPN > 1 = the cull/pop loop reads the top POPN entries per
   trip (the stack drain after the closest hit runs at ~1 lane, one
   dependent LDS per culled entry) */
#ifndef BARNEY_W11A_POPN
# define BARNEY_W11A_POPN 1
#endif
/* w11a: LTV 1 = the leaf-batching test takes the inner-node lanes
   from the head's alive vote (one vote less per iteration) */
#ifndef BARNEY_W11A_LTV
# define BARNEY_W11A_LTV 0
#endif
/* w11a: QDPF 0 = no L1 prefetch of the descend target in the 64-byte
   (QN) visit (it is loaded one loop head later), 1 = inner targets
   (m6), 2 = also leaf targets (their triangles: leaf lanes wait for
   LT batching, so the prefetch has time to land) */
#ifndef BARNEY_W11A_QDPF
# define BARNEY_W11A_QDPF 1
#endif
/* w11a: FIN 1 = a visit / leaf that leaves the stack empty ends the ray
   right there (not via the pop loop's empty test) */
#ifndef BARNEY_W11A_FIN
# define BARNEY_W11A_FIN 0
#endif
/* w11a: PPF 1 = L1 prefetch of the node an inline pop (POPV) takes */
#ifndef BARNEY_W11A_PPF
# define BARNEY_W11A_PPF 0
#endif
/* w11a: PARK 1 = bestPrim / bary / rayIdx (written on a hit or a refill,
   read only by the hit-record write) live in local memory, not in
   registers (the kernel is capped at 64) */
#ifndef BARNEY_W11A_PARK
# define BARNEY_W11A_PARK 0
#endif
#ifndef BARNEY_W11A_OODRE
# define BARNEY_W11A_OODRE 1
#endif
#if defined(__CUDACC__)
      namespace w9b {
        /*! [0] S (chunks per warp, power of two), [1] K (refill when
            fewer than K lanes busy), [2] LT (leaf batching: lanes at a
            leaf wait while fewer than LT lanes are at one and some lane
            is at an inner node; 0 = off); set by the host per launch */
        static __constant__ uint32_t c_cfg[4];
        /*! host: BN_W9B="genMask,S,K,minWarps,LT,S0,S2" (S = gen 1,
            S0 / S2 = gens 0 / 2, default S) */
        inline const int *cfg()
        {
          static int c[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
          if (c[0] < 0) {
            c[0] = BARNEY_W9B_GENS; c[1] = BARNEY_W9B_S; c[2] = BARNEY_W9B_K;
            c[3] = BARNEY_W9B_MINWARPS; c[4] = BARNEY_W9B_LT;
            const char *e = getenv("BN_W9B");
            c[7] = BARNEY_W9B_DPF;
            if (e) sscanf(e,"%d,%d,%d,%d,%d,%d,%d,%d",&c[0],&c[1],&c[2],&c[3],&c[4],&c[5],&c[6],&c[7]);
            if (c[5] < 0) c[5] = c[1];
            if (c[6] < 0) c[6] = c[1];
          }
          return c;
        }
        /*! host: chunks per warp for an m3 launch of nChunks chunks of
            generation gen (<= 1: launch the plain m3 kernel) */
        inline uint32_t pickS(int gen, uint32_t nChunks, cudaStream_t s)
        {
          const int *c = cfg();
          if (gen < 0 || gen > 7 || !((c[0] >> gen) & 1)) return 0;
          const uint32_t S0 = (uint32_t)(gen == 0 ? c[5] : gen == 2 ? c[6] : c[1]);
          uint32_t S = S0;
          if (nChunks >= (1u << 20) || 32u*S0 >= 4096u) return 0;
#if BARNEY_W9B_CONST
          // S, K, LT compiled in: S cannot shrink
          S = BARNEY_W9B_S;
          if (nChunks % S || nChunks/S < (uint32_t)c[3]) return 0;
#endif
          while (S > 1 && (nChunks % S || nChunks/S < (uint32_t)c[3])) S >>= 1;
          if (S < 1 || (S == 1 && S0 > 1)) return 0;
          // p7a: c_cfg is a per-device __constant__: cache the last
          // upload per device (as w3b::prepare's state map), else a
          // second GPU would keep its stale (or never-written) config
          struct Last { uint32_t v[4]; };
          static std::map<int,Last> lastByDev;
          int dev = 0; cudaGetDevice(&dev);
          const uint32_t v[4] = {S,(uint32_t)c[2],(uint32_t)c[4],(uint32_t)c[7]};
          auto it = lastByDev.find(dev);
          if (it == lastByDev.end() || memcmp(v,it->second.v,sizeof(v))) {
            cudaMemcpyToSymbolAsync(c_cfg,v,sizeof(v),0,cudaMemcpyHostToDevice,s);
            Last l; memcpy(l.v,v,sizeof(v)); lastByDev[dev] = l;
          }
          return S;
        }
      }
#endif
#if BARNEY_W11B_DF
      namespace w11bdf {
        /*! host: m3r/m3rq grid for nChunks chunks at S per warp: at most
            BN_W11B_DFW (default BARNEY_W11B_DFW) warps per SM (all
            resident: the warps fetch chunks until the queue is empty);
            0 = chunks/S */
#if BARNEY_W11B_DF
# error "w11b DF (dynamic chunk fetch, refuted, off) is not merged into the m7 refill loop"
#endif
#ifndef BARNEY_W11B_DFW
# define BARNEY_W11B_DFW 28
#endif
        inline uint32_t grid(uint32_t nChunks, uint32_t S)
        {
          static int w = -1, sms = 0;
          if (w < 0) {
            const char *e = getenv("BN_W11B_DFW");
            w = e ? atoi(e) : BARNEY_W11B_DFW;
            int dev = 0; cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
          }
          const uint32_t n = nChunks/S;
          if (w <= 0) return n;
          const uint32_t m = (uint32_t)w*(uint32_t)sms;
          return n < m ? n : m;
        }
      }
#endif
#if RTC_DEVICE_CODE

      template<typename Class, bool QN>
      __device__ __forceinline__
      void traceRefill(TraceInterface &ti)
      {
        static_assert(BLOCK == 32, "w9b: one warp per block");
#if BARNEY_W9B_CONST
        constexpr uint32_t S = BARNEY_W9B_S, KREF = BARNEY_W9B_K;
        constexpr uint32_t LT = BARNEY_W9B_LT;
        constexpr uint32_t TOTAL = 32u*S;
#else
        const uint32_t S = w9b::c_cfg[0], KREF = w9b::c_cfg[1];
        const uint32_t LT = w9b::c_cfg[2];
        const uint32_t TOTAL = 32u*S;
#endif
        __shared__ StackEntry s_ent[SMEM_DEPTH][BLOCK];
        const uint32_t S0 = (uint32_t)__cvta_generic_to_shared(&s_ent[0][0]);
        if (S0 != BARNEY_TRI_SMEM_OFS) __trap();  // see LeanStack
        const LeanStack stk{};
        const uint32_t S_END = stk.sEnd();
#if BARNEY_W11A_PARK
        // w11a PARK: l_ent[LOCAL_DEPTH] = (bestPrim, rayIdx),
        // l_ent[LOCAL_DEPTH+1] = bary (local memory, not registers)
        StackEntry l_ent[LOCAL_DEPTH+2];
# define W11_PK l_ent[LOCAL_DEPTH]
# define W11_PB l_ent[LOCAL_DEPTH+1]
#else
        StackEntry l_ent[LOCAL_DEPTH];
#endif
        const uint32_t lane = threadIdx.x;
        const uint32_t spBase = S0 + lane*(uint32_t)sizeof(StackEntry);
        const float INF = __int_as_float(0x7f800000);
        const float t0 = 0.f;
        // this warp's chunks: lane k < S holds the k-th
#if BARNEY_W11B_DF
        // DF: the grid may be smaller than chunks/S; the host passes the
        // chunk count in ti.soupHits >> 1 (bit 0 = the w8 soup flag)
        const unsigned G = (unsigned)ti.soupHits >> 1;
#else
        const unsigned G = gridDim.x * S;
#endif
        uint32_t myChunk = 0;
#if BARNEY_W3B_LPT
        if (lane < S)
          myChunk = w3b::chunkOf<1>(blockIdx.x*S + lane,G);
#else
        if (lane < S)
          myChunk = G-1u-(blockIdx.x*S + lane);
#endif

        // world: one instance (host-checked)
        // (the instance pointer is re-read in the refill block: kept
        // live across the loop it spilled the node pointer)
        auto instOf = [&]() -> const InstanceGroup::InstanceRecord * {
          rtc::AccelHandle acc = 0;
          vec3f o_, d_; float a_, b_; bool c_; int r_;
          Class::getRay(ti,0x7fffffff,acc,o_,d_,a_,b_,c_,r_);
          return ((const InstanceGroup::DeviceRecord *)acc)->instanceRecords;
        };
        rtc::AccelHandle accel = 0;
        {
          vec3f o_, d_; float a_, b_; bool c_; int r_;
          Class::getRay(ti,0x7fffffff,accel,o_,d_,a_,b_,c_,r_);
        }
        const InstanceGroup::DeviceRecord *model
          = (const InstanceGroup::DeviceRecord *)accel;
        if (!model || !model->instanceRecords) return; // (host-checked)
        const InstanceGroup::InstanceRecord *inst0 = model->instanceRecords;
        const WideNode *nodes = (const WideNode *)(QN ? inst0->group.wide4q
                                                    : inst0->group.wide4);
        const float4 *triV = inst0->group.triV;
        TraceInterface::HitRecord *const hitRecords = ti.hitRecords;

        // per-lane ray state
#if BARNEY_W11A_PARK
        W11_PK = make_uint2(0xffffffffu,0xffffffffu);
        W11_PB = make_uint2(0u,0u);
#else
        int      rayIdx = -1;     // ray whose record is pending (-1 none)
#endif
        bool     alive = false;   // lane walks a ray
        vec3f    o(0.f), dv(1.f), rcp(1.f);
        vec3f    ood(0.f);
        float    tmax = 0.f;
#if !BARNEY_W11A_PARK
        int      bestPrim = -1;
        vec2f    bary(0.f);
#endif
        uint32_t spA = spBase, spB = spBase;
        uint32_t ref = 0;
        // cn: bits 0..19 this lane's chunk id (lanes < S), bits 20..31
        // the warp-uniform next unassigned slot (one register: as two,
        // ptxas spilled one and reloaded it every iteration)
        uint32_t cn = myChunk;
#if BARNEY_W11B_DF
        /* w11b DF: dynamic chunk fetch. Local fetch q (warp-uniform
           count nf) took global ticket T_q (= the m3 dispatch position
           of the static scheme, so chunk = chunkOf(T_q) and the w4b slot
           is T_q); lane q%32 holds T_q / chunk in ringT / ringC and
           s_rem[q%32] counts its rays not yet recorded. pos = next local
           position (q*32 + i) to hand out. */
        __shared__ uint32_t s_rem[32];
        s_rem[lane] = 0u;
        __syncwarp();
        uint32_t *const dynp = w3b::ctlK<1>().dyn;
        uint32_t *const w4bD = (uint32_t *)((uintptr_t)w3b::ctlK<1>().done & ~(uintptr_t)1);
        uint32_t ringT = 0u, ringC = 0u;
        uint32_t pos = 0u, nf = 0u;
        bool exhausted = false;
        uint32_t myR = 0u;
        /* warp-uniform call: lanes with d set count one finished ray of
           ring slot r; the lane that finishes a chunk publishes it */
        auto dfDone = [&](bool d, uint32_t r) {
          __syncwarp();
          const uint32_t T = __shfl_sync(0xffffffffu,ringT,r);
          const uint32_t C = __shfl_sync(0xffffffffu,ringC,r);
          if (d && atomicSub(&s_rem[r],1u) == 1u && w4bD)
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(w4bD+4+T), "r"(C+1u) : "memory");
        };
#endif

        auto pushEnt = [&](uint32_t x, uint32_t y) -> bool {
          if (spA < S_END) stk.st(spA,x,y);
          else if (spA < S_END + LOCAL_DEPTH*ROW)
            l_ent[localIdx(spA,S_END)] = make_uint2(x,y);
          else return false;
          spA += ROW;
          return true;
        };
        // finished ray -> hit record (as traceTrianglesOnly writes it)
        auto writeRec = [&](const InstanceGroup::InstanceRecord *inst) {
#if BARNEY_W11A_PARK
          const int bestPrim = (int)W11_PK.x, rayIdx = (int)W11_PK.y;
          const vec2f bary(__uint_as_float(W11_PB.x),__uint_as_float(W11_PB.y));
#endif
          TraceInterface::HitRecord h;
          h.primID = -1;
          h.geomID = 0;
          h.instID = -1;
          h.tMax   = (tmax == 3.402823466e38f) ? INF : tmax;
          h.triangleBarycentrics = bary;
          if (bestPrim >= 0) {
            const GeomGroup::DeviceRecord &bg = inst->group;
#if BARNEY_W8_SOUPHIT
            // p7a: as m5's m3 (traceTrianglesOnly): fused frames record
            // the soup slot (geomID | W8_SOUP_FLAG, | W8_OCC_FLAG for
            // occlusion rays), else the prim record from the slot's w words
            if ((ti.soupHits & 1) && bg.triV) {
              h.primID = bestPrim;
              h.geomID = W8_SOUP_FLAG
                | ((spB & 1u) ? W8_OCC_FLAG
                   : (BARNEY_W8_ONEGEOM && bg.w8OneGeom) ? 0
                   : (int)__float_as_uint
                   (__ldg((const float *)(bg.triV + 3*(uint32_t)bestPrim) + 3)));
# if BARNEY_W8_EPIIDS
            } else if (bg.triV) {
              const float *sw = (const float *)(bg.triV + 3*(uint32_t)bestPrim);
              h.primID = (int)__float_as_uint(__ldg(sw + 7));
              h.geomID = (int)__float_as_uint(__ldg(sw + 3));
# endif
            } else
#endif
            {
              const GeomGroup::Prim prim = bg.prims[bestPrim];
              h.primID = prim.primID;
              h.geomID = prim.geomID;
            }
            h.instID = 0;
            h.tMax   = tmax;
          }
          hitRecords[rayIdx] = h;
        };

        while (true) {
#if BARNEY_W11A_LTV
          unsigned am = __ballot_sync(0xffffffffu,alive);
#else
          const unsigned am = __ballot_sync(0xffffffffu,alive);
#endif
          if ((cn >> 20) >= TOTAL) {
            if (am == 0u) break;
          } else if ((uint32_t)__popc(am) < KREF) {
            // ---- refill: idle lanes take the next rays, in lane order
            const unsigned dm = ~am;
            const uint32_t j = (cn >> 20) + __popc(dm & ((1u << lane) - 1u));
            const uint32_t ch
              = __shfl_sync(0xffffffffu,cn,(j >> 5) & (S-1)) & 0xfffffu;
            cn += (uint32_t)__popc(dm) << 20;
            if (w9b::c_cfg[3] & 12u) {
              // prefetch the records the next refill takes
              const uint32_t jn = (cn >> 20) + lane;
              const uint32_t chn
                = __shfl_sync(0xffffffffu,cn,(jn >> 5) & (S-1)) & 0xfffffu;
              if (jn < TOTAL)
                Class::prefetchRay(ti,(int)(chn*32u + (jn & 31u)),
                                   (w9b::c_cfg[3] & 8u) != 0u);
            }
            if (!alive) {
              vec3f org, dir; float r0, r1; bool term = false; int rid;
              rtc::AccelHandle acc = 0;
              const bool got
                = Class::getRay(ti,j < TOTAL ? (int)(ch*32u + (j & 31u))
                                : 0x7fffffff,acc,org,dir,r0,r1,term,rid);
              const InstanceGroup::InstanceRecord *inst
                = ((const InstanceGroup::DeviceRecord *)acc)->instanceRecords;
#if BARNEY_W11A_PARK
              if ((int)W11_PK.y >= 0) writeRec(inst);
              W11_PK = make_uint2(0xffffffffu,got ? (uint32_t)rid : 0xffffffffu);
              W11_PB = make_uint2(0u,0u);
#else
              if (rayIdx >= 0) writeRec(inst);
              rayIdx = -1;
#endif
              if (got) {
#if !BARNEY_W11A_PARK
                rayIdx = rid;
#endif
                // as traceRayT + traceTrianglesOnly set it up
                if (fabsf(dir.x) < 1e-6f) dir.x = 1e-6f;
                if (fabsf(dir.y) < 1e-6f) dir.y = 1e-6f;
                if (fabsf(dir.z) < 1e-6f) dir.z = 1e-6f;
                o = xfmPoint(inst->worldToObjectXfm,org);
                dv = xfmVector(inst->worldToObjectXfm,dir);
                if (dv.x == 0.f) dv.x = 1e-20f;
                if (dv.y == 0.f) dv.y = 1e-20f;
                if (dv.z == 0.f) dv.z = 1e-20f;
                rcp = vec3f(1.f/dv.x,1.f/dv.y,1.f/dv.z);
                ood = o * rcp;
                tmax = fminf(r1,3.402823466e38f);
#if !BARNEY_W11A_PARK
                bestPrim = -1;
                bary = vec2f(0.f);
#endif
                spA = spBase;
                spB = spBase | (term ? 1u : 0u);
                ref = 0;
                alive = true;
                BN_TRAV_STAT(0); BN_TRAV_OCC(0,term);
              }
            }
#if BARNEY_W11A_LTV
            am = __ballot_sync(0xffffffffu,alive);
#endif
          }
          if (LT) {
            // leaf batching: hold leaf lanes back while few are at a leaf
            // (one vote merged into the head's: +0.4..0.8%, w9b_r6)
            const bool atLeaf = alive && (ref & WideNode4::LEAF);
            const unsigned lm = __ballot_sync(0xffffffffu,atLeaf);
#if BARNEY_W11A_LTV
            // w11a: the inner-node lanes from the head's vote (re-voted
            // only after a refill)
            const unsigned im = am & ~lm;
#else
            const unsigned im = __ballot_sync(0xffffffffu,alive && !atLeaf);
#endif
            if (atLeaf && im != 0u && (uint32_t)__popc(lm) < LT) continue;
          }
          if (!alive) continue;

          // ---- one visit (traverseWide4, m4 defaults)
          if (!(ref & WideNode4::LEAF)) {
            float dd[4];
            uint32_t rf[4];
#if BARNEY_W11A_POPV
            // w11a: the stack top, for a visit that hits no child
            const bool tOk = ((spA ^ spB) > 1u) && spA - ROW < S_END;
            StackEntry te = make_uint2(0u,0u);
            if constexpr (!QN) { if (tOk) te = stk.ld(spA - ROW); }
#endif
            BN_TRAV_STAT(1); BN_TRAV_OCC(1,spB & 1u);
#if BARNEY_W9A_SATSEL && BARNEY_W9A_NOTMAX
            // p7a: w9a SATSEL + NOTMAX, as traverseWide4 (BN_DSEL /
            // BN_TOUTMAX / BN_DHIT read tcull)
            const float tcull = fminf(tmax,0x1p100f);
#endif
            if constexpr (QN) {
              const uintptr_t nb = (uintptr_t)nodes + ((uintptr_t)ref << 6);
              float4 a0, a1, b0, b1;
              ldg256((const float *)nb,a0,a1);
              ldg256((const float *)(nb + 32),b0,b1);
#if BARNEY_W11A_POPV
              if (tOk) te = stk.ld(spA - ROW);
#endif
#if BARNEY_W11A_OODRE && !(BARNEY_W12B_F2 & 4)
              const vec3f ood = o * rcp;
#endif
              auto U4 = [](const float4 &v) {
                return make_uint4(__float_as_uint(v.x),__float_as_uint(v.y),
                                  __float_as_uint(v.z),__float_as_uint(v.w)); };
              const uint4 Q0 = U4(a0), Q1 = U4(a1), Q2 = U4(b0), Q3 = U4(b1);
              rf[0] = Q0.x; rf[1] = Q0.y; rf[2] = Q1.x; rf[3] = Q1.y;
#if (BARNEY_W12B_F2 & 4) && BARNEY_W11A_OODRE
              // w12b: x/y setup as FMUL2 / FFMA2 (same roundings)
              const float2 rxy = w12bP(rcp.x,rcp.y);
              const float2 Rxy = __fmul2_rn(w12bP(b0.z,b0.w),rxy);
              const float2 oxy = __fmul2_rn(w12bP(o.x,o.y),rxy);
              const float2 Cxy = __ffma2_rn(w12bP(b1.x,b1.y),rxy,w12bP(-oxy.x,-oxy.y));
              const float Rx = Rxy.x, Ry = Rxy.y, Cx = Cxy.x, Cy = Cxy.y;
              const float Rz = __uint_as_float(Q3.w)*rcp.z;
              const float Cz = fmaf(__uint_as_float(Q3.z),rcp.z,-(o.z*rcp.z));
#else
              const float Rx = __uint_as_float(Q2.z)*rcp.x;
              const float Ry = __uint_as_float(Q2.w)*rcp.y;
              const float Rz = __uint_as_float(Q3.w)*rcp.z;
              const float Cx = fmaf(__uint_as_float(Q3.x),rcp.x,-ood.x);
              const float Cy = fmaf(__uint_as_float(Q3.y),rcp.y,-ood.y);
              const float Cz = fmaf(__uint_as_float(Q3.z),rcp.z,-ood.z);
#endif
              const bool sx = rcp.x < 0.f, sy = rcp.y < 0.f, sz = rcp.z < 0.f;
              const uint32_t nX = sx ? Q0.w : Q0.z, fX = sx ? Q0.z : Q0.w;
              const uint32_t nY = sy ? Q1.w : Q1.z, fY = sy ? Q1.z : Q1.w;
              const uint32_t nZ = sz ? Q2.y : Q2.x, fZ = sz ? Q2.x : Q2.y;
              const uint32_t K = *(const volatile uint32_t *)&c_w4aK;
#if BARNEY_W11D_SHFAR && BARNEY_W9A_SATSEL && BARNEY_W9A_NOTMAX
              const float sgnS = (spB & 1u) ? -1.f : 1.f;
# if BARNEY_W11D_SHLEAF
              const uint32_t leafBiasBits = (spB & 1u) ? __float_as_uint(-0x1p60f) : 0u;
# endif
#endif
#if (BARNEY_W12B_F2 & 1) && BARNEY_W9A_SATSEL && BARNEY_W9A_NOTMAX
# if BARNEY_W11D_SHFAR
              {
                // w12b x w11d: paired slabs (tout includes tmax), then the
                // SHFAR key tin*sgnS + sat*2^127 (+ leaf bias), paired
                float tin_[4], tout_[4];
                w12bQSlab<true>(nX,fX,nY,fY,nZ,fZ,K,Rx,Ry,Rz,Cx,Cy,Cz,t0,tmax,tin_,tout_);
#pragma unroll
                for (int p = 0; p < 2; p++) {
                  float sa, sb;
                  asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(sa) : "f"(tin_[2*p]), "f"(tout_[2*p]));
                  asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(sb) : "f"(tin_[2*p+1]), "f"(tout_[2*p+1]));
#  if BARNEY_W11D_SHLEAF
                  const float ba = __int_as_float(((int)rf[2*p] >> 31) & (int)leafBiasBits);
                  const float bb = __int_as_float(((int)rf[2*p+1] >> 31) & (int)leafBiasBits);
#  else
                  const float ba = 0.f, bb = 0.f;
#  endif
                  const float2 s2 = __ffma2_rn(w12bP(sa,sb),w12bB(0x1p127f),w12bP(ba,bb));
                  const float2 r = __ffma2_rn(w12bP(tin_[2*p],tin_[2*p+1]),w12bB(sgnS),s2);
                  dd[2*p] = r.x; dd[2*p+1] = r.y;
                }
              }
# else
              // w12b: 12 FFMA2 for the 24 planes, select FFMAs paired
              w12bQDD<1>(nX,fX,nY,fY,nZ,fZ,K,Rx,Ry,Rz,Cx,Cy,Cz,t0,dd);
# endif
#else
              auto FQ = [K](uint32_t w, uint32_t sel)
              { return __uint_as_float(__byte_perm(w,K,sel)); };
#pragma unroll
              for (int k = 0; k < 4; k++) {
                const uint32_t sel = 0x7604u | ((uint32_t)k << 4);
                const float x0 = fmaf(FQ(nX,sel),Rx,Cx), x1 = fmaf(FQ(fX,sel),Rx,Cx);
                const float y0 = fmaf(FQ(nY,sel),Ry,Cy), y1 = fmaf(FQ(fY,sel),Ry,Cy);
                const float z0 = fmaf(FQ(nZ,sel),Rz,Cz), z1 = fmaf(FQ(fZ,sel),Rz,Cz);
                const float tin = fmaxf(fmaxf(x0,y0),fmaxf(z0,t0));
#if BARNEY_W11D_SHFAR && BARNEY_W9A_SATSEL && BARNEY_W9A_NOTMAX
                // w11d: occlusion lanes sort farthest entry first (key
                // -tin; tout includes tmax since -tin <= tcull always)
                const float tout = fminf(fminf(x1,y1),fminf(z1,tmax));
                float sat_;
                asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(sat_) : "f"(tin), "f"(tout));
#if BARNEY_W11D_SHLEAF
                // occlusion lanes: leaf children before inner ones
                const float bias_ = __int_as_float
                  (((int)rf[k] >> 31) & (int)leafBiasBits);
                dd[k] = fmaf(tin,sgnS,fmaf(sat_,0x1p127f,bias_));
#else
                dd[k] = fmaf(tin,sgnS,sat_*0x1p127f);
#endif
#else
                const float tout = fminf(fminf(x1,y1),BN_TOUTMAX(z1));
                dd[k] = BN_DSEL(tin,tout);
#endif
              }
#endif
            } else {
              const uintptr_t nb = (uintptr_t)(nodes + ref) | ((ref & 7u) << 4);
              auto at = [nb](uint32_t off) { return (const float4 *)(nb ^ off); };
              uint32_t mx, my, mz;
              asm volatile("shr.s32 %0, %1, 31;" : "=r"(mx) : "r"(__float_as_uint(rcp.x)));
              asm volatile("shr.s32 %0, %1, 31;" : "=r"(my) : "r"(__float_as_uint(rcp.y)));
              asm volatile("shr.s32 %0, %1, 31;" : "=r"(mz) : "r"(__float_as_uint(rcp.z)));
              const float4 nx = __ldg(at(mx & 0x30u)), fx = __ldg(at(~mx & 0x30u));
              const float4 ny = __ldg(at(0x10u ^ (my & 0x50u))), fy = __ldg(at(0x10u ^ (~my & 0x50u)));
              const float4 nz = __ldg(at(0x20u ^ (mz & 0x70u))), fz = __ldg(at(0x20u ^ (~mz & 0x70u)));
              float4 qa, qb;
              ldg256((const float *)(((uintptr_t)(nodes + ref))
                                     | (~((ref & 7u) << 4) & 0x60u)),qa,qb);
              rf[0] = __float_as_uint(qa.x); rf[1] = __float_as_uint(qa.y);
              rf[2] = __float_as_uint(qa.z); rf[3] = __float_as_uint(qa.w);
              const uint32_t zb = (__float_as_uint(qa.x) ^ __float_as_uint(qb.x))
                & (__float_as_uint(nx.x) | __float_as_uint(fx.x) | __float_as_uint(ny.x))
                & (__float_as_uint(fy.x) | __float_as_uint(nz.x) | __float_as_uint(fz.x));
              const float zw = __uint_as_float(zb);
              const vec3f nood(fmaf(-o.x,rcp.x,zw),fmaf(-o.y,rcp.y,zw),fmaf(-o.z,rcp.z,zw));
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
                const float x0 = W12B_SL(NX[k],rcp.x,nood.x), x1 = W12B_SL(FX[k],rcp.x,nood.x);
                const float y0 = W12B_SL(NY[k],rcp.y,nood.y), y1 = W12B_SL(FY[k],rcp.y,nood.y);
                const float z0 = W12B_SL(NZ[k],rcp.z,nood.z), z1 = W12B_SL(FZ[k],rcp.z,nood.z);
#undef W12B_SL
                const float tin = fmaxf(fmaxf(x0,y0),fmaxf(z0,t0));
                const float tout = fminf(fminf(x1,y1),BN_TOUTMAX(z1));
                dd[k] = BN_DSEL(tin,tout);
              }
            }
            cswap(dd[0],rf[0],dd[1],rf[1]);
            cswap(dd[2],rf[2],dd[3],rf[3]);
            cswap(dd[0],rf[0],dd[2],rf[2]);
            if constexpr (QN) {
              if (BARNEY_W11A_QDPF == 2
                  || (BARNEY_W11A_QDPF && !(rf[0] & WideNode4::LEAF)))
                pf2Ref<QN>(nodes,triV,rf[0],BN_DHIT(dd[0]));
            } else if (w9b::c_cfg[3] & 3u) {
              // descend prefetch (w6a e1/e1v2): the kernel is
              // latency-bound once refill raised the lanes per issue
              if ((w9b::c_cfg[3] & 2u) || !(rf[0] & WideNode4::LEAF))
                pf2Ref<QN>(nodes,triV,rf[0],BN_DHIT(dd[0]));
            }
#if BARNEY_W12B_PSORT
            // w12b: partial sort, the optimal 5-swap network without
            // (1,3): slot 0 is the nearest, slot 1 is usually (not
            // always: 4 of 24 orders) the second nearest. Slots 1..3
            // may be misordered, which only costs visits (pops cull by
            // distance: any order is correct); hits are not a prefix
            // (PSORT 2: no compare-swap after the nearest is fixed)
            if (BARNEY_W12B_PSORT == 1) cswap(dd[1],rf[1],dd[2],rf[2]);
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
                for (int k = 3; k >= 1; k--) {
                  if (!BN_DHIT(dd[k])) continue;
                  pushEnt(rf[k],__float_as_uint(dd[k]));
                }
              }
              ref = rf[0];
              continue;
            }
#else
            cswap(dd[1],rf[1],dd[3],rf[3]);
            cswap(dd[1],rf[1],dd[2],rf[2]);
            if (BN_DHIT(dd[0])) {
              const bool v1 = BN_DHIT(dd[1]), v2 = BN_DHIT(dd[2]), v3 = BN_DHIT(dd[3]);
              const int np = (int)v1 + (int)v2 + (int)v3;
              if (spA + 2*ROW < S_END) {
                const uint32_t top = spA + (uint32_t)np * ROW;
                if (v1) stk.st(top - 1*ROW,rf[1],__float_as_uint(dd[1]));
                if (v2) stk.st(top - 2*ROW,rf[2],__float_as_uint(dd[2]));
                if (v3) stk.st(top - 3*ROW,rf[3],__float_as_uint(dd[3]));
                spA = top;
              } else {
                for (int k = 3; k >= 1; k--) {
                  if (!BN_DHIT(dd[k])) continue;
                  pushEnt(rf[k],__float_as_uint(dd[k]));
                }
              }
              ref = rf[0];
              continue;
            }
#endif
#if BARNEY_W11A_POPV
            if (tOk && __uint_as_float(te.y) <= tmax) {
# if BARNEY_W11A_PPF
              // L1 prefetch of the popped node (as the descend target's)
              if (QN) pf2Ref<QN>(nodes,triV,te.x,true);
# endif
              spA -= ROW; ref = te.x; continue;
            }
# if BARNEY_W11A_FIN
            if ((spA ^ spB) <= 1u) goto finished;
# endif
#endif
          } else {
            const uint32_t ofs = ref & ((1u << WideNode4::OFS_BITS)-1);
            const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
            const float4 *tp = triV + 3*ofs;
            BN_TRAV_STAT(2); BN_TRAV_OCC(2,spB & 1u);
#if BARNEY_TRAV_STATS
            for (uint32_t k_ = 0; k_ < cnt; k_++) { BN_TRAV_STAT(3); BN_TRAV_OCC(3,spB & 1u); }
#endif
            const bool peOk = !(((spA) ^ spB) <= 1u) && spA - ROW < S_END;
            StackEntry pe = make_uint2(0u,0u);
            if (peOk) pe = stk.ld(spA - ROW);
            const bool pf2Do = peOk && __uint_as_float(pe.y) <= tmax;
            pf2Ref<QN>(nodes,triV,pe.x,pf2Do);
            if (cnt > 2) {
              const char *q = (const char *)(tp + 6);
              const uintptr_t e = (uintptr_t)(tp + 3*min(cnt,(uint32_t)16)) - 1;
              for (uintptr_t a = (uintptr_t)q & ~(uintptr_t)31; a <= e; a += 32)
                pf2Addr((const void *)a);
            }
#if BARNEY_W11A_PARK
            bool hitHere = false;
#endif
            for (uint32_t i = 0; i < cnt; i += 2) {
              float4 TA[2], TB[2], TC[2];
#pragma unroll
              for (int j = 0; j < 2; j++) {
                const float4 *q = tp + 3*min(i+j,cnt-1);
                TA[j] = __ldg(q+0); TB[j] = __ldg(q+1); TC[j] = __ldg(q+2);
              }
              uint32_t wb = 0u;
#pragma unroll
              for (int j = 0; j < 2; j++)
#if BARNEY_W8_SOUPHIT
                // p7a: w8 soup: v0.w / e1.w hold geomID / primID, e2.w is
                // 0, so (A|B)&C is the exact zero tied to all three loads
                wb |= (__float_as_uint(TA[j].w) | __float_as_uint(TB[j].w))
                  & __float_as_uint(TC[j].w);
#else
                wb |= __float_as_uint(TA[j].w) | __float_as_uint(TB[j].w)
                  | __float_as_uint(TC[j].w);
#endif
              wb &= pe.y;
              const float wz = __uint_as_float(wb);
#pragma unroll
              for (int j = 0; j < 2; j++) {
                const uint32_t k = min(i+j,cnt-1);
                float t, u, v;
                bool hit = intersectMTtie(TA[j],TB[j],TC[j],o,dv,wz,t0,tmax,t,u,v);
                if (hit) {
                  tmax = t;
#if BARNEY_W11A_PARK
                  W11_PK.x = ofs+k;
                  W11_PB = make_uint2(__float_as_uint(u),__float_as_uint(v));
                  hitHere = true;
#else
                  bestPrim = (int)(ofs+k);
                  bary = vec2f(u,v);
#endif
                }
              }
            }
#if BARNEY_W11A_PARK
            if ((spB & 1u) && hitHere) goto finished;
#else
            if ((spB & 1u) && bestPrim >= 0) goto finished;
#endif
            if (peOk) {
              spA -= ROW;
              if (__uint_as_float(pe.y) <= tmax) { ref = pe.x; continue; }
            }
#if BARNEY_W11A_FIN
            else if ((spA ^ spB) <= 1u) goto finished;
#endif
          }
          // ---- pop the nearest pending entry still in front of tmax
          while (true) {
            if (((spA ^ spB) <= 1u)) goto finished;
#if BARNEY_W11A_POPN > 1
            // w11a: read the top POPN entries at once (independent LDS),
            // take the first one in front of tmax, else drop them all
            if (spA - ROW < S_END) {
              const uint32_t n = (spA - (spB & ~1u)) / ROW;  // >= 1
              float    ed[BARNEY_W11A_POPN];
              uint32_t er[BARNEY_W11A_POPN];
#pragma unroll
              for (int k = 0; k < BARNEY_W11A_POPN; k++) {
                StackEntry e = make_uint2(0u,0x7f800000u);
                if ((uint32_t)k < n) e = stk.ld(spA - (uint32_t)(k+1)*ROW);
                er[k] = e.x; ed[k] = __uint_as_float(e.y);
              }
              uint32_t f = BARNEY_W11A_POPN, fr = 0u;
#pragma unroll
              for (int k = BARNEY_W11A_POPN-1; k >= 0; k--)
                if (ed[k] <= tmax) { f = (uint32_t)k; fr = er[k]; }
              if (f < BARNEY_W11A_POPN) {
                spA -= (f+1u)*ROW; ref = fr; break;
              }
              spA -= min(n,(uint32_t)BARNEY_W11A_POPN)*ROW;
              continue;
            }
#endif
            spA -= ROW;
            const StackEntry ent = (spA < S_END) ? stk.ld(spA)
              : l_ent[localIdx(spA,S_END)];
            if (__uint_as_float(ent.y) <= tmax) { ref = ent.x; break; }
          }
          continue;
        finished:
          alive = false;
        }
#if BARNEY_W11A_PARK
        if ((int)W11_PK.y >= 0) writeRec(instOf());
# undef W11_PK
# undef W11_PB
#else
        if (rayIdx >= 0) writeRec(instOf());
#endif
      }
#endif
