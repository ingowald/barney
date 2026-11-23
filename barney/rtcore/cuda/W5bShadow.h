// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* w5b: any-hit (shadow / occlusion) walk of one BLAS as a 4-wide BVH.
   Included inside namespace rtc::tri of TraceInterface.h, right after
   traverseWide4 (same stack layout, node format and triangle soup).

   A shadow ray only asks "is there any hit in [t0,tmax)?":
   - tmax never shrinks before the walk ends (the first hit ends it), so
     every pushed child stays valid: the stack holds only refs and a pop
     is one LDS, no cull loop;
   - the child order only matters for occluded rays (an unoccluded ray
     visits the same nodes in any order): BARNEY_W5B_ORDER
       0 = slot order (descend the first hit slot, push the others),
       1 = nearest hit child first (argmin), the others unsorted,
       2 = full sort as traverseWide4 (control),
       3 = farthest entry first, 4 = longest overlap (tout-tin) first
       (3/4: others unsorted), 5 = reverse slot order, 6 = full sort
       farthest entry first (default), 7 = by midpoint, 8 = by exit;
   - no closest-hit bookkeeping (t/prim/u/v only written once, on the
     hit that ends the walk).
   Used only by warps whose rays are all shadow rays (see
   traceTrianglesOnly<..,ANY>; BARNEY_W5B_SHADOW). */
#ifndef BARNEY_W5B_ORDER
# define BARNEY_W5B_ORDER 6
#endif
/* 1: read the stack top (the pop after a leaf) together with the
   triangle loads, tied into the batch zero */
/* 1: octant near/far slab test (BARNEY_WIDE_SWZ 2 nodes): per axis only
   the near and the far plane chunk, chosen once per walk from the sign of
   rcp; refs + the zero pad chunk in one 256-bit load whose zero half ties
   every slab FFMA to all loads (as traverseWide4's BN_WIDE_OCT 3) */
#ifndef BARNEY_W5B_OCT
# define BARNEY_W5B_OCT 0
#endif
#if BARNEY_W5B_OCT && (BARNEY_WIDE_SWZ != 2 || BARNEY_WIDE_QUANT)
# error "BARNEY_W5B_OCT needs BARNEY_WIDE_SWZ 2"
#endif
/* p5 (port onto m4): QN = walk the 64-byte quantized node copy
   (p4a, WideNode4Q2; decode as traverseWide4's QN path, Q256 2 + QOFS) */
#if BN_QN && (BARNEY_W4A_Q256 != 2 || !BARNEY_W4A_QOFS)
# error "traverseWide4Any<QN> implements BARNEY_W4A_Q256 2 + BARNEY_W4A_QOFS only"
#endif
/* p7a (w9a SATSEL in the any-hit walk): in the 64-byte (QN) visit the
   farthest-first key of a child is fma(sat(tin - tout), 2^127, -tin)
   (FADD.SAT + FFMA on the FMA pipe) instead of FSETP + FSEL: a hit
   gives -tin exactly, a miss >= 2^100 - tin (sorted last); a child is
   used iff key < 2^100 (a miss with tin - tout < 2^-27 is visited:
   conservative). QN boxes are finite (empty slots are the soup-slot-0
   leaf, Group.cu k_quantWide), so -tin is never -inf. tout keeps tm
   (NOTMAX would break the hit prefix of the farthest-first sort). The
   128-byte visit keeps the exact select (+inf empty boxes).
   Default 0: neutral on blobs (4.2M 1.725 -> 1.727, 125M 2.261 -> 2.256
   ms, perf-out/p7a/ab3_anysat.txt), m19qq is gen 2 only */
#ifndef BARNEY_P7A_ANYSAT
# define BARNEY_P7A_ANYSAT 0
#endif
#ifndef BARNEY_W5B_POPSPEC
# define BARNEY_W5B_POPSPEC 1
#endif
/* p5: L1 prefetches as m3 has them (pf2Ref, BARNEY_PF2_SITES 2):
   PFDESC 1 = the descend target (inner node) once the sort has fixed
   it (w4a PFDESC); PFTOP 1 = the stack top (the pop after a leaf), read
   with the triangle loads (pf PF2 TOPPF) */
#ifndef BARNEY_W5B_PFDESC
# define BARNEY_W5B_PFDESC 0
#endif
#ifndef BARNEY_W5B_PFTOP
# define BARNEY_W5B_PFTOP 1  // p5: gen 2 125M -20 us, 4.2M -6 us
#endif
#if (BARNEY_W5B_PFDESC || BARNEY_W5B_PFTOP) && !(BARNEY_PF2_SITES & 2)
# error "BARNEY_W5B_PFDESC / PFTOP need pf2Ref (BARNEY_PF2_SITES & 2)"
#endif

/* w11a: leaf batching in the any-hit walk (0 = off, else the
   minimum number of converged lanes at a leaf) */
#ifndef BARNEY_W11A_ALT
# define BARNEY_W11A_ALT 0
#endif
/* w11a: APOPV 1 = the QN visit reads the stack top with the node loads
   and a visit that hits no child takes it (as m3rq's POPV) */
#ifndef BARNEY_W11A_APOPV
# define BARNEY_W11A_APOPV 0
#endif
/* with BN_QN, rf/dd/h are declared before the QN / 128-byte branch */
#if BN_QN
# define W5B_RF(a,b,c,d) rf[0] = (a); rf[1] = (b); rf[2] = (c); rf[3] = (d);
# define W5B_DECL_DH
#else
# define W5B_RF(a,b,c,d) uint32_t rf[4] = { (a), (b), (c), (d) };
# define W5B_DECL_DH float dd[4]; bool h[4];
#endif
    namespace tri {
      __device__ __forceinline__ void stRef(uint32_t a, uint32_t x)
      {
#if BARNEY_TRI_LEAN_STACK == 3
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(x));
#else
        static_assert(BARNEY_TRI_LEAN_STACK == 3, "w5b needs the lean stack");
#endif
      }
      __device__ __forceinline__ uint32_t ldRef(uint32_t a)
      {
        uint32_t x;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(x) : "r"(a));
        return x;
      }

      /* BARNEY_W5B_NOINLINE 1: an ABI call (the inlined walk made the
         m19 kernel copy its 176-B parameter to local memory) */
#ifndef BARNEY_W5B_NOINLINE
# define BARNEY_W5B_NOINLINE 0
#endif
      template<bool QN = false>
#if BARNEY_W5B_NOINLINE
      __device__ __noinline__
#else
      __device__ __forceinline__
#endif
      bool traverseWide4Any(const WideNode *nodes, const float4 *triV,
                            const vec3f &o, const vec3f &d, float t0,
                            float &tmax, int &bestPrim, vec2f &bary,
                            uint32_t spBase, const LeanStack stk,
                            StackEntry *l_ent)
      {
        const vec3f rcp(1.f/d.x,1.f/d.y,1.f/d.z);
        const vec3f nood = -(o * rcp);
        const float tm = tmax;
        const float INF = __int_as_float(0x7f800000);
        // p7a: child-used test of the sorted keys (see BARNEY_P7A_ANYSAT)
#if BARNEY_P7A_ANYSAT && BARNEY_W5B_ORDER == 6
# define W5B_HIT(x) (QN ? ((x) < 0x1p100f) : ((x) != INF))
#else
# define W5B_HIT(x) ((x) != INF)
#endif
        const uint32_t S_END = stk.sEnd();
        uint32_t spA = spBase;
        // fast push of up to 3 entries needs spA + 2*ROW < S_END
        auto pushSlow = [&](uint32_t x) {
          if (spA < S_END) stRef(spA,x);
          else if (spA < S_END + LOCAL_DEPTH*ROW)
            l_ent[localIdx(spA,S_END)].x = x;
          else return; // overflow (cannot happen for sane trees)
          spA += ROW;
        };
#if BARNEY_W5B_OCT
        // byte offsets of the near-plane chunks (far = near ^ 0x30/0x50/0x70)
        const uint32_t oX = (__float_as_uint(rcp.x) >> 31) ? 0x30u : 0x00u;
        const uint32_t oY = (__float_as_uint(rcp.y) >> 31) ? 0x40u : 0x10u;
        const uint32_t oZ = (__float_as_uint(rcp.z) >> 31) ? 0x50u : 0x20u;
#endif
        uint32_t ref = 0;
        while (true) {
#if BARNEY_W11A_ALT
          // w11a: leaf batching (as w9b's LT): a lane at a leaf waits
          // while fewer than ALT of the converged lanes are at a leaf and
          // some converged lane is at an inner node
          {
            const unsigned act = __activemask();
            const bool atLeaf = (ref & WideNode4::LEAF) != 0u;
            const unsigned lm = __ballot_sync(act,atLeaf);
            if (atLeaf && lm != act
                && (uint32_t)__popc(lm) < (uint32_t)BARNEY_W11A_ALT) continue;
          }
#endif
          if (!(ref & WideNode4::LEAF)) {
            BN_TRAV_STAT(1);
#if BARNEY_W11A_APOPV
            // w11a: the stack top, for a visit that hits no child (the
            // pop's LDS leaves the next node fetch's dependency chain)
            const bool tOk = QN && spA != spBase && spA - ROW < S_END;
            uint32_t te = 0u;
#endif
#if BN_QN
            float dd[4]; bool h[4]; uint32_t rf[4];
            if constexpr (QN) {
              // p5: 64-byte quantized node (as traverseWide4's QN visit)
              const uintptr_t nb = (uintptr_t)nodes + ((uintptr_t)ref << 6);
              float4 a0, a1, b0, b1;
              ldg256((const float *)nb,a0,a1);
              ldg256((const float *)(nb + 32),b0,b1);
#if BARNEY_W11A_APOPV
              if (tOk) te = ldRef(spA - ROW);
#endif
              const uint32_t Q0x = __float_as_uint(a0.x), Q0y = __float_as_uint(a0.y);
              const uint32_t Q0z = __float_as_uint(a0.z), Q0w = __float_as_uint(a0.w);
              const uint32_t Q1x = __float_as_uint(a1.x), Q1y = __float_as_uint(a1.y);
              const uint32_t Q1z = __float_as_uint(a1.z), Q1w = __float_as_uint(a1.w);
              const uint32_t Q2x = __float_as_uint(b0.x), Q2y = __float_as_uint(b0.y);
              rf[0] = Q0x; rf[1] = Q0y; rf[2] = Q1x; rf[3] = Q1y;
#if BARNEY_W12B_F2 & 4
              // w12b: x/y setup as FMUL2 / FFMA2 (same roundings)
              const float2 rxy = w12bP(rcp.x,rcp.y);
              const float2 Rxy = __fmul2_rn(w12bP(b0.z,b0.w),rxy);
              const float2 Cxy = __ffma2_rn(w12bP(b1.x,b1.y),rxy,w12bP(nood.x,nood.y));
              const float Rx = Rxy.x, Ry = Rxy.y, Rz = b1.w*rcp.z;
              const float Cx = Cxy.x, Cy = Cxy.y;
              const float Cz = fmaf(b1.z,rcp.z,nood.z);
#else
              const float Rx = b0.z*rcp.x, Ry = b0.w*rcp.y, Rz = b1.w*rcp.z;
              const float Cx = fmaf(b1.x,rcp.x,nood.x);
              const float Cy = fmaf(b1.y,rcp.y,nood.y);
              const float Cz = fmaf(b1.z,rcp.z,nood.z);
#endif
              const bool sx = rcp.x < 0.f, sy = rcp.y < 0.f, sz = rcp.z < 0.f;
              const uint32_t nX = sx ? Q0w : Q0z, fX = sx ? Q0z : Q0w;
              const uint32_t nY = sy ? Q1w : Q1z, fY = sy ? Q1z : Q1w;
              const uint32_t nZ = sz ? Q2y : Q2x, fZ = sz ? Q2x : Q2y;
              const uint32_t K = *(const volatile uint32_t *)&c_w4aK;
#if (BARNEY_W12B_F2 & 1) && BARNEY_W5B_ORDER == 6
              // w12b: 12 FFMA2 for the 24 planes (m16qq)
              {
                float tin[4], tout[4];
                w12bQSlab<true>(nX,fX,nY,fY,nZ,fZ,K,Rx,Ry,Rz,Cx,Cy,Cz,t0,tm,tin,tout);
# if BARNEY_P7A_ANYSAT
                // p7a key fma(sat(tin - tout), 2^127, -tin), FFMA paired
                float sd[4];
#pragma unroll
                for (int k = 0; k < 4; k++)
                  asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(sd[k]) : "f"(tin[k]), "f"(tout[k]));
                const float2 ka = __ffma2_rn(w12bP(sd[0],sd[1]),w12bB(0x1p127f),w12bP(-tin[0],-tin[1]));
                const float2 kb = __ffma2_rn(w12bP(sd[2],sd[3]),w12bB(0x1p127f),w12bP(-tin[2],-tin[3]));
                dd[0] = ka.x; dd[1] = ka.y; dd[2] = kb.x; dd[3] = kb.y;
#pragma unroll
                for (int k = 0; k < 4; k++) h[k] = dd[k] < 0x1p100f;
# else
#pragma unroll
                for (int k = 0; k < 4; k++) {
                  h[k] = tin[k] <= tout[k];
                  dd[k] = h[k] ? -tin[k] : INF;
                }
# endif
              }
              if (false)
#endif
#pragma unroll
              for (int k = 0; k < 4; k++) {
                auto FQ = [K](uint32_t w, uint32_t sel)
                { return __uint_as_float(__byte_perm(w,K,sel)); };
                const uint32_t sel = 0x7604u | ((uint32_t)k << 4);
                const float x0 = fmaf(FQ(nX,sel),Rx,Cx), x1 = fmaf(FQ(fX,sel),Rx,Cx);
                const float y0 = fmaf(FQ(nY,sel),Ry,Cy), y1 = fmaf(FQ(fY,sel),Ry,Cy);
                const float z0 = fmaf(FQ(nZ,sel),Rz,Cz), z1 = fmaf(FQ(fZ,sel),Rz,Cz);
                const float tin  = fmaxf(fmaxf(x0,y0),fmaxf(z0,t0));
                const float tout = fminf(fminf(x1,y1),fminf(z1,tm));
# if BARNEY_W5B_ORDER == 6 && BARNEY_P7A_ANYSAT
                float sd;
                asm("sub.rn.sat.f32 %0, %1, %2;" : "=f"(sd) : "f"(tin), "f"(tout));
                dd[k] = fmaf(sd,0x1p127f,-tin);
                h[k] = dd[k] < 0x1p100f;
# elif BARNEY_W5B_ORDER == 6
                h[k] = tin <= tout;
                dd[k] = h[k] ? -tin : INF;
# else
#  error "traverseWide4Any<QN> implements BARNEY_W5B_ORDER 6 only"
# endif
              }
            } else {
#else
            static_assert(!QN, "QN needs BN_QN");
#endif
#if BARNEY_W5B_OCT
            const uintptr_t nb = (uintptr_t)(nodes + ref) | ((ref & 7u) << 4);
            auto at = [nb](uint32_t off) { return (const float4 *)(nb ^ off); };
            const float4 nx = __ldg(at(oX)), fx = __ldg(at(oX ^ 0x30u));
            const float4 ny = __ldg(at(oY)), fy = __ldg(at(oY ^ 0x50u));
            const float4 nz = __ldg(at(oZ)), fz = __ldg(at(oZ ^ 0x70u));
            // refs (chunk 6) + pad (chunk 7, zero): one 32-B slot pair
            float4 qa, qb;
            ldg256((const float *)(((uintptr_t)(nodes + ref))
                                   | (~((ref & 7u) << 4) & 0x60u)),qa,qb);
# if BARNEY_W4D_PADREF
            // p5: m4's pad chunk is a copy of the refs (w4d PADREF): the
            // refs are either half and the tie zero is qa.x ^ qb.x
            W5B_RF(__float_as_uint(qa.x), __float_as_uint(qa.y),
                   __float_as_uint(qa.z), __float_as_uint(qa.w));
            const uint32_t zb = (__float_as_uint(qa.x) ^ __float_as_uint(qb.x))
# else
            W5B_RF(__float_as_uint(qa.x) | __float_as_uint(qb.x),
                   __float_as_uint(qa.y) | __float_as_uint(qb.y),
                   __float_as_uint(qa.z) | __float_as_uint(qb.z),
                   __float_as_uint(qa.w) | __float_as_uint(qb.w));
            const uint32_t zb = (__float_as_uint(qa.x) & __float_as_uint(qb.x))
# endif
              & (__float_as_uint(nx.x) | __float_as_uint(fx.x) | __float_as_uint(ny.x))
              & (__float_as_uint(fy.x) | __float_as_uint(nz.x) | __float_as_uint(fz.x));
            const float zw = __uint_as_float(zb);
            const vec3f noz(fmaf(-o.x,rcp.x,zw),fmaf(-o.y,rcp.y,zw),fmaf(-o.z,rcp.z,zw));
            const float NX[4] = {nx.x,nx.y,nx.z,nx.w}, FX[4] = {fx.x,fx.y,fx.z,fx.w};
            const float NY[4] = {ny.x,ny.y,ny.z,ny.w}, FY[4] = {fy.x,fy.y,fy.z,fy.w};
            const float NZ[4] = {nz.x,nz.y,nz.z,nz.w}, FZ[4] = {fz.x,fz.y,fz.z,fz.w};
            W5B_DECL_DH
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const float tin = fmaxf(fmaxf(fmaf(NX[k],rcp.x,noz.x),fmaf(NY[k],rcp.y,noz.y)),
                                      fmaxf(fmaf(NZ[k],rcp.z,noz.z),t0));
              const float tout = fminf(fminf(fmaf(FX[k],rcp.x,noz.x),fmaf(FY[k],rcp.y,noz.y)),
                                       fminf(fmaf(FZ[k],rcp.z,noz.z),tm));
#else
            const WideChildren wc = loadWide(nodes,ref);
            const float4 lx = wc.lx, ly = wc.ly, lz = wc.lz;
            const float4 hx = wc.hx, hy = wc.hy, hz = wc.hz;
            const uint4  rr = wc.rr;
            W5B_RF(rr.x, rr.y, rr.z, rr.w);
            const float LX[4] = {lx.x,lx.y,lx.z,lx.w}, LY[4] = {ly.x,ly.y,ly.z,ly.w};
            const float LZ[4] = {lz.x,lz.y,lz.z,lz.w}, HX[4] = {hx.x,hx.y,hx.z,hx.w};
            const float HY[4] = {hy.x,hy.y,hy.z,hy.w}, HZ[4] = {hz.x,hz.y,hz.z,hz.w};
            W5B_DECL_DH
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const float x0 = fmaf(LX[k],rcp.x,nood.x), x1 = fmaf(HX[k],rcp.x,nood.x);
              const float y0 = fmaf(LY[k],rcp.y,nood.y), y1 = fmaf(HY[k],rcp.y,nood.y);
              const float z0 = fmaf(LZ[k],rcp.z,nood.z), z1 = fmaf(HZ[k],rcp.z,nood.z);
              const float tin
                = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),t0));
              const float tout
                = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),tm));
#endif
              h[k] = tin <= tout;
# if BARNEY_W5B_ORDER == 3
              dd[k] = h[k] ? tin : -INF;          // farthest entry first
# elif BARNEY_W5B_ORDER == 4
              dd[k] = h[k] ? tout - tin : -INF;   // longest overlap first
# elif BARNEY_W5B_ORDER == 6
              dd[k] = h[k] ? -tin : INF;          // full sort, farthest first
# elif BARNEY_W5B_ORDER == 7
              dd[k] = h[k] ? -(tin + tout) : INF; // farthest midpoint first
# elif BARNEY_W5B_ORDER == 8
              dd[k] = h[k] ? -tout : INF;         // farthest exit first
# else
              dd[k] = h[k] ? tin : INF;
# endif
            }
#if BN_QN
            } // !QN
#endif
#if BARNEY_W5B_ORDER == 2 || BARNEY_W5B_ORDER >= 6
            cswap(dd[0],rf[0],dd[1],rf[1]);
            cswap(dd[2],rf[2],dd[3],rf[3]);
            cswap(dd[0],rf[0],dd[2],rf[2]);
#if BARNEY_W5B_PFDESC
            if (!(rf[0] & WideNode4::LEAF))
              pf2Ref<QN>(nodes,triV,rf[0],W5B_HIT(dd[0]));
#endif
/* w12b: APSORT (QN any-hit visit, m16qq): descend the farthest hit
   child; 1 = the next pop is the second farthest (one more
   compare-swap), 2 = the other hits unordered. Default 0: 2 gives
   -0.2..-0.4% (4.2M) / -0.7..-0.8% (125M), below the keep rule */
#ifndef BARNEY_W12B_APSORT
# define BARNEY_W12B_APSORT 0
#endif
#if BARNEY_W12B_APSORT
            if constexpr (QN) {
              if (BARNEY_W12B_APSORT == 1) cswap(dd[1],rf[1],dd[2],rf[2]);
              if (W5B_HIT(dd[0])) {
                const bool v1 = W5B_HIT(dd[1]), v2 = W5B_HIT(dd[2]), v3 = W5B_HIT(dd[3]);
                if (spA + 2*ROW < S_END) {
                  const uint32_t p2 = spA + (v3 ? ROW : 0u);
                  const uint32_t p1 = p2 + (v2 ? ROW : 0u);
                  if (v3) stRef(spA,rf[3]);
                  if (v2) stRef(p2,rf[2]);
                  if (v1) stRef(p1,rf[1]);
                  spA = p1 + (v1 ? ROW : 0u);
                } else {
#pragma unroll
                  for (int k = 3; k >= 1; k--) if (W5B_HIT(dd[k])) pushSlow(rf[k]);
                }
                ref = rf[0];
                continue;
              }
            } else
#endif
            {
            cswap(dd[1],rf[1],dd[3],rf[3]);
            cswap(dd[1],rf[1],dd[2],rf[2]);
            }
            if (W5B_HIT(dd[0])) {
              const bool v1 = W5B_HIT(dd[1]), v2 = W5B_HIT(dd[2]), v3 = W5B_HIT(dd[3]);
              if (spA + 2*ROW < S_END) {
                const uint32_t top = spA + (uint32_t)((int)v1 + (int)v2 + (int)v3) * ROW;
                if (v1) stRef(top - 1*ROW,rf[1]);
                if (v2) stRef(top - 2*ROW,rf[2]);
                if (v3) stRef(top - 3*ROW,rf[3]);
                spA = top;
              } else {
#pragma unroll
                for (int k = 3; k >= 1; k--) if (W5B_HIT(dd[k])) pushSlow(rf[k]);
              }
              ref = rf[0];
              continue;
            }
#if BARNEY_W11A_APOPV
            if (tOk) { spA -= ROW; ref = te; continue; }
#endif
#else
            (void)dd;
            if (h[0] | h[1] | h[2] | h[3]) {
# if BARNEY_W5B_ORDER == 1 || BARNEY_W5B_ORDER == 3 || BARNEY_W5B_ORDER == 4
              // descend the best hit child (1: min key, 3/4: max key),
              // push the other hits
#  if BARNEY_W5B_ORDER == 1
              const float m = fminf(fminf(dd[0],dd[1]),fminf(dd[2],dd[3]));
#  else
              const float m = fmaxf(fmaxf(dd[0],dd[1]),fmaxf(dd[2],dd[3]));
#  endif
              const bool s0 = dd[0] == m;
              const bool s1 = !s0 && dd[1] == m;
              const bool s2 = !s0 && !s1 && dd[2] == m;
              const bool s3 = !s0 && !s1 && !s2;
              const bool e0 = h[0] && !s0, e1 = h[1] && !s1;
              const bool e2 = h[2] && !s2, e3 = h[3] && !s3;
              const uint32_t nref = s0 ? rf[0] : s1 ? rf[1] : s2 ? rf[2] : rf[3];
# elif BARNEY_W5B_ORDER == 5
              // descend the last hit slot, pops in reverse slot order
              const bool e3 = false;
              const bool e2 = h[2] && h[3];
              const bool e1 = h[1] && (h[3] | h[2]);
              const bool e0 = h[0] && (h[3] | h[2] | h[1]);
              const uint32_t nref = h[3] ? rf[3] : h[2] ? rf[2] : h[1] ? rf[1] : rf[0];
# else
              // descend the first hit slot, push the other hits
              const bool e0 = false;
              const bool e1 = h[1] && h[0];
              const bool e2 = h[2] && (h[0] | h[1]);
              const bool e3 = h[3] && (h[0] | h[1] | h[2]);
              const uint32_t nref = h[0] ? rf[0] : h[1] ? rf[1] : h[2] ? rf[2] : rf[3];
# endif
              if (spA + 2*ROW < S_END) {
                uint32_t p = spA;
# if BARNEY_W5B_ORDER == 5
                if (e0) { stRef(p,rf[0]); p += ROW; }
                if (e1) { stRef(p,rf[1]); p += ROW; }
                if (e2) { stRef(p,rf[2]); p += ROW; }
# else
                if (e3) { stRef(p,rf[3]); p += ROW; }
                if (e2) { stRef(p,rf[2]); p += ROW; }
                if (e1) { stRef(p,rf[1]); p += ROW; }
                if (e0) { stRef(p,rf[0]); p += ROW; }
# endif
                spA = p;
              } else {
# if BARNEY_W5B_ORDER == 5
                if (e0) pushSlow(rf[0]);
                if (e1) pushSlow(rf[1]);
                if (e2) pushSlow(rf[2]);
# else
                if (e3) pushSlow(rf[3]);
                if (e2) pushSlow(rf[2]);
                if (e1) pushSlow(rf[1]);
                if (e0) pushSlow(rf[0]);
# endif
              }
              ref = nref;
              continue;
            }
#endif
          } else {
            BN_TRAV_STAT(2);
            const uint32_t ofs = ref & ((1u << WideNode4::OFS_BITS)-1);
            const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
            const float4 *tp = triV + 3*ofs;
#if BARNEY_W5B_POPSPEC
            // the pop after this leaf (no cull: every pending entry is
            // still valid): read it with the triangle loads
            const bool peOk = spA != spBase && spA - ROW < S_END;
            uint32_t pe = 0u;
            if (peOk) pe = ldRef(spA - ROW);
#endif
#if BARNEY_W5B_PFTOP && BARNEY_W5B_POPSPEC
            pf2Ref<QN>(nodes,triV,pe,peOk);
#endif
            for (uint32_t i = 0; i < cnt; i += 2) {
              float4 TA[2], TB[2], TC[2];
#pragma unroll
              for (int j = 0; j < 2; j++) {
                const float4 *q = tp + 3*min(i+j,cnt-1);
                TA[j] = __ldg(q+0); TB[j] = __ldg(q+1); TC[j] = __ldg(q+2);
              }
              // exact zero tying every test to all loads of the batch
              // (the soup's w words are 0; see traverseWide4)
              uint32_t wb = 0u;
#pragma unroll
              for (int j = 0; j < 2; j++)
#if BARNEY_W8_SOUPHIT
                // p5 (w8): v0.w / e1.w hold the prim record, e2.w is 0:
                // (A|B)&C is the exact 0 that depends on all three loads
                wb |= (__float_as_uint(TA[j].w) | __float_as_uint(TB[j].w))
                  & __float_as_uint(TC[j].w);
#else
                wb |= __float_as_uint(TA[j].w) | __float_as_uint(TB[j].w)
                  | __float_as_uint(TC[j].w);
#endif
#if BARNEY_W5B_POPSPEC
              wb &= pe;
#endif
              const float wz = __uint_as_float(wb);
#if BARNEY_W4D_TIE4
              // p5 (w4d TIE4): wz as the addend of the cross products
              // (bit-identical to intersectMTfast up to the sign of 0)
              float ta, ua, va, tb, ub, vb;
              BN_TRAV_STAT(3);
              const bool ha = intersectMTtie(TA[0],TB[0],TC[0],o,d,wz,t0,tm,ta,ua,va);
              const bool hb = intersectMTtie(TA[1],TB[1],TC[1],o,d,wz,t0,tm,tb,ub,vb);
#else
#pragma unroll
              for (int j = 0; j < 2; j++) {
                TA[j].x += wz; TA[j].y += wz; TA[j].z += wz;
                TC[j].x += wz; TC[j].y += wz; TC[j].z += wz;
              }
              float ta, ua, va, tb, ub, vb;
              BN_TRAV_STAT(3);
              const bool ha = intersectMTfast(TA[0],TB[0],TC[0],o,d,t0,tm,ta,ua,va);
              const bool hb = intersectMTfast(TA[1],TB[1],TC[1],o,d,t0,tm,tb,ub,vb);
#endif
              if (ha | hb) {
                tmax = ha ? ta : tb;
                bary = ha ? vec2f(ua,va) : vec2f(ub,vb);
                bestPrim = (int)(ofs + (ha ? i : min(i+1,cnt-1)));
                return true;
              }
            }
#if BARNEY_W5B_POPSPEC
            if (peOk) { spA -= ROW; ref = pe; continue; }
#endif
          }
          // pop (every pending entry is in front of tmax)
          if (spA == spBase) return false;
          spA -= ROW;
          ref = (spA < S_END) ? ldRef(spA) : l_ent[localIdx(spA,S_END)].x;
        }
      }
    } // namespace tri
#undef W5B_RF
#undef W5B_DECL_DH
#undef W5B_HIT
