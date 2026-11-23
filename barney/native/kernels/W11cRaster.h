// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! w11c: gen-0 primary visibility by "ray raster" instead of BVH
    traversal (included by traceRays.cu only).

    For every triangle of the soup (v0, e1, e2 per BVH prim slot): project
    it with the frame's pinhole camera, take the bounding box of the
    pixels whose (jittered) camera ray can pass through it, and test each
    of those pixels' ACTUAL queue rays (the 32-B hot records generateRays
    wrote) with the m3q leaf test (intersectMTtie, bit-identical t/u/v).
    Hits go into a per-ray 64-bit key (t bits << 32 | slot) by atomicMin;
    a resolve pass writes the hit records exactly as m3q does (soup slot,
    W8_SOUP_FLAG geomID, instID 0, tMax = t; misses keep the ray tMax).
    Same closest hit as traversal up to exact-t ties (lowest slot wins).

    - k_clear: tile -> launch slot map (keys and the piece counter are
      left clean by the previous frame's k_resolve)
    - k_binWarp2: one thread per triangle (projection, pixel box); boxes
      of <= BN_W11C_SMALL (64) pixels give (triangle, pixel) pairs spread
      over the 32 lanes of the warp (prefix sum, owner map in shared
      memory); each pair loads the pixel's hot ray record (one 256-bit
      load) and runs the m3q triangle test. Larger boxes are cut into
      pieces of BARNEY_W11C_PIECE (4) 4x8 warp blocks (32 consecutive
      queue slots each), k_big tests them one warp per piece.
    - blobs 4.2M (GB200): 1.8 + 196 + 29 + 23 us vs m3q 415 us; L1/TEX
      throughput bound (ncu 94%); 32M pairs for 2.07M rays
    - BN_W11C: 0 off, 1 on (default), 2 = raster AND m3q, compare the
      hit records (prints counts). Compile switch BARNEY_W11C (W11cWorld.h)
    - triangles crossing the camera plane get the exact projective box
      (extended to the screen edge along the crossing directions);
      triangles entirely behind it are culled
    - host eligibility: generation 0, splitTrace 3 + fused resolve
      (soup hit records), single identity triangle instance (w11c world),
      pinhole perspective, fixed gen slots (4x8 warp shape), one device,
      and numPrims <= BN_W11C_MAXF * numRays (125M keeps m3q)
    - w13a: windowed owner map (L1 for the rays), k_big2 (ILP), big
      triangles listed (BIGL) and resolved per 4x8 block by the gen-0
      shade, which also resolves the keys itself (FUSE, no k_resolve);
      MAXF 4 -> 7 */
#pragma once

#include "rtcore/cuda/W11cWorld.h"
#include "rtcore/cuda/W8Locality.h"
#include "native/kernels/W11cIsect.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace BARNEY_NS {
  namespace native {
    namespace w11c {

      struct Params {
        const float4 *triV;
        uint32_t numPrims;
        uint32_t oneGeom;
        // projection: (a,b,c) = M^-1 (P - lens); px = b/a*kx+ox, py = c/a*ky+oy
        float lx, ly, lz;
        float m0x, m0y, m0z, m1x, m1y, m1z, m2x, m2y, m2z;
        float kx, ox, ky, oy;
        int   PW, PH, ntx;     // padded screen (whole tiles)
        int   numRays;
        int   small;           // max pixel box tested per thread
        const uint4 *rays;     // hot records, 2 x uint4 per slot
        const int  *tileSlot;  // [ty*ntx+tx] -> launch slot
        unsigned long long *keys;
        uint4   *pieces;
        int     *counter;      // [0] = pieces
        int      pieceCap;
        unsigned long long *stats;  // BN_W11C=2: [0] pairs, [1] culled, [2] boxed tris
        float2  *samples;      // [iy*PW+ix]: the pixel's ray direction projected (pixel coords)
        int      use2d;        // 2D edge pretest on the samples before the ray test
        int      ld256;        // rays as one 256-bit load
        int      piece;        // warp blocks per piece (<= 65535)
        float    pad;          // box padding (pixels, plus 1e-5 relative)
        int      bigSquare;    // k_big: pixel-square vs projected triangle pretest
        int      clearKeys;    // k_clear resets the keys (else k_resolve left them clean)
        uint4   *bigList;      // w13a BIGL: (tri, ix0|iy0<<16, ix1|iy1<<16, 0), count counter[2]
        int      bigCap;       // 0 = off
      };
      /*! a triangle's 2D edge functions in pixel space (normalized: the
          value is the signed distance in pixels); pass-all when the
          projection is not safe (camera-plane crossers, degenerate) */
      struct Edges { float a[3], b[3], c[3], eps; };
      __device__ __forceinline__ void passAll(Edges &e)
      {
#pragma unroll
        for (int k = 0; k < 3; k++) { e.a[k] = 0.f; e.b[k] = 0.f; e.c[k] = 1.f; }
        e.eps = 0.f;
      }
      __device__ __forceinline__ bool inside2d(const Edges &e, float2 q)
      {
        if (isinf(q.x)) return true;
        bool in = true;
#pragma unroll
        for (int k = 0; k < 3; k++)
          in &= fmaf(e.a[k],q.x,fmaf(e.b[k],q.y,e.c[k])) >= -e.eps;
        return in;
      }

#ifndef BARNEY_W13A_MAXF
# define BARNEY_W13A_MAXF 7.f
#endif
#ifndef BARNEY_W11C_PIECE
# define BARNEY_W11C_PIECE 4
#endif
      enum { PIECE = BARNEY_W11C_PIECE };
#ifndef BARNEY_W11C_LD256
# define BARNEY_W11C_LD256 0
#endif

      /*! the queue ray of a slot as m3q sees it (traceRays.dev.cu +
          traceRayT fixups; identity instance transform) */
      __device__ __forceinline__
      void loadRay(const uint4 *rays, int slot, vec3f &o, vec3f &d, float &t1raw,
                   bool ld256 = false)
      {
        uint4 q0, q1;
        if (BARNEY_W11C_LD256 || ld256)
          asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                       : "=r"(q0.x),"=r"(q0.y),"=r"(q0.z),"=r"(q0.w),
                         "=r"(q1.x),"=r"(q1.y),"=r"(q1.z),"=r"(q1.w)
                       : "l"(rays + 2*slot));
        else { q0 = __ldg(rays + 2*slot); q1 = __ldg(rays + 2*slot + 1); }
        o = vec3f(__uint_as_float(q0.x),__uint_as_float(q0.y),__uint_as_float(q0.z));
        d = vec3f(__uint_as_float(q0.w),__uint_as_float(q1.x),__uint_as_float(q1.y));
        t1raw = __uint_as_float(q1.z);
        fixDir(d);
      }

      __device__ __forceinline__ int slotOf(const Params &p, int ix, int iy)
      {
        const int ts = __ldg(p.tileSlot + (iy >> 5)*p.ntx + (ix >> 5));
        return (ts << 10)
          + (((((iy & 31) >> 3) << 3) + ((ix & 31) >> 2)) << 5)
          + ((iy & 7) << 2) + (ix & 3);
      }

      __device__ __forceinline__
      void testSlot(const Params &p, const float4 &A, const float4 &B,
                    const float4 &C, float wz, uint32_t prim, int slot)
      {
        vec3f o, d; float t1raw;
        loadRay(p.rays,slot,o,d,t1raw,p.ld256);
        const float t1 = fminf(t1raw,3.402823466e38f);
        float t, u, v;
        if (isect(A,B,C,o,d,wz,t1,t,u,v)) {
          const unsigned long long key
            = ((unsigned long long)__float_as_uint(t) << 32) | prim;
          atomicMin(p.keys + slot,key);
        }
      }

      __global__ void k_clear(Params p, const int2 *tileDescs,
                              const int *order, int numTiles)
      {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i < p.numRays) {
          if (p.clearKeys) p.keys[i] = ~0ull;
          if (p.use2d) {
            const int tileID = order ? order[i >> 10] : (i >> 10);
            const int2 lo = tileDescs[tileID];
            const int lp = i & 1023, wi = lp >> 5, ln = lp & 31;
            const int ix = lo.x + (wi % 8)*4 + (ln % 4);
            const int iy = lo.y + (wi / 8)*8 + (ln / 4);
            const uint4 q0 = __ldg(p.rays + 2*i), q1 = __ldg(p.rays + 2*i + 1);
            const float dx = __uint_as_float(q0.w), dy = __uint_as_float(q1.x),
              dz = __uint_as_float(q1.y);
            const float a = p.m0x*dx + p.m0y*dy + p.m0z*dz;
            const float b = p.m1x*dx + p.m1y*dy + p.m1z*dz;
            const float c = p.m2x*dx + p.m2y*dy + p.m2z*dz;
            float2 q = make_float2(b/a*p.kx + p.ox, c/a*p.ky + p.oy);
            // (no valid projection: a NaN sample fails every edge test,
            //  so mark it pass-all instead)
            if (!(a > 0.f) || !(fabsf(q.x) < 1e7f) || !(fabsf(q.y) < 1e7f))
              q = make_float2(__int_as_float(0x7f800000),0.f);
            p.samples[iy*p.PW + ix] = q;
          }
        }
        if (i < numTiles) {
          const int tileID = order ? order[i] : i;
          const int2 lo = tileDescs[tileID];
          ((int *)p.tileSlot)[(lo.y >> 5)*p.ntx + (lo.x >> 5)] = i;
        }
        if (i == 0 && p.clearKeys) p.counter[0] = 0;
        // w13a BIGL: the big-triangle list is read by every k_resolve /
        // gen-0 shade thread, so it is reset here, at the next frame
        if (i == 0) p.counter[2] = 0;
      }

      /*! pixel box of one triangle; false if empty */
      __device__ __forceinline__
      bool pixelBox(const Params &p, const float4 &A, const float4 &B,
                    const float4 &C, int &ix0, int &iy0, int &ix1, int &iy1,
                    Edges *E = nullptr)
      {
        float va[3], vb[3], vc[3];
        const float X[3] = { A.x, A.x + B.x, A.x + C.x };
        const float Y[3] = { A.y, A.y + B.y, A.y + C.y };
        const float Z[3] = { A.z, A.z + B.z, A.z + C.z };
#pragma unroll
        for (int k = 0; k < 3; k++) {
          const float dx = X[k] - p.lx, dy = Y[k] - p.ly, dz = Z[k] - p.lz;
          va[k] = p.m0x*dx + p.m0y*dy + p.m0z*dz;
          vb[k] = p.m1x*dx + p.m1y*dy + p.m1z*dz;
          vc[k] = p.m2x*dx + p.m2y*dy + p.m2z*dz;
        }
        const float INF = __int_as_float(0x7f800000);
        float xmin = INF, xmax = -INF, ymin = INF, ymax = -INF;
        int nPos = 0;
#pragma unroll
        for (int k = 0; k < 3; k++) {
          if (va[k] > 0.f) {
            nPos++;
            const float ia = __fdividef(1.f,va[k]);
            const float px = vb[k]*ia*p.kx + p.ox;
            const float py = vc[k]*ia*p.ky + p.oy;
            xmin = fminf(xmin,px); xmax = fmaxf(xmax,px);
            ymin = fminf(ymin,py); ymax = fmaxf(ymax,py);
          }
        }
        if (nPos == 0) return false;
        if (E) {
          passAll(*E);
          if (nPos == 3) {
            float PX[3], PY[3];
#pragma unroll
            for (int k = 0; k < 3; k++) {
              PX[k] = vb[k]/va[k]*p.kx + p.ox;
              PY[k] = vc[k]/va[k]*p.ky + p.oy;
            }
            const float maxc = fmaxf(fmaxf(fabsf(xmin),fabsf(xmax)),
                                     fmaxf(fabsf(ymin),fabsf(ymax)));
            const float area2 = (PX[1]-PX[0])*(PY[2]-PY[0])
              - (PY[1]-PY[0])*(PX[2]-PX[0]);
            bool ok = maxc < 1e6f && fabsf(area2) > 1e-6f;
            Edges e;
#pragma unroll
            for (int k = 0; k < 3; k++) {
              const int j = (k+1)%3;
              float nx = -(PY[j]-PY[k]), ny = PX[j]-PX[k];
              if (area2 < 0.f) { nx = -nx; ny = -ny; }
              const float len = sqrtf(nx*nx+ny*ny);
              ok &= len > 1e-4f;
              const float il = 1.f/len;
              e.a[k] = nx*il; e.b[k] = ny*il;
              e.c[k] = -(e.a[k]*PX[k] + e.b[k]*PY[k]);
            }
            e.eps = 0.02f + 2e-5f*maxc;
            if (ok) *E = e;
          }
        }
        if (nPos < 3) {
          // crossing points of the camera plane a = 0: the image of the
          // part in front runs off to infinity along (b0*kx, c0*ky)
#pragma unroll
          for (int k = 0; k < 3; k++) {
            const int j = (k+1)%3;
            if ((va[k] > 0.f) == (va[j] > 0.f)) continue;
            const float s = va[k]/(va[k]-va[j]);
            const float b0 = (vb[k] + s*(vb[j]-vb[k]))*p.kx;
            const float c0 = (vc[k] + s*(vc[j]-vc[k]))*p.ky;
            const float eb = 1e-3f*(fabsf(vb[k])+fabsf(vb[j]))*fabsf(p.kx);
            const float ec = 1e-3f*(fabsf(vc[k])+fabsf(vc[j]))*fabsf(p.ky);
            if (b0 >= -eb) xmax = INF;
            if (b0 <=  eb) xmin = -INF;
            if (c0 >= -ec) ymax = INF;
            if (c0 <=  ec) ymin = -INF;
          }
        }
        // pixel ix samples x in [ix, ix+1) (jitter) or ix+.5
        const float PAD = p.pad;
        const float lox = xmin - PAD - 1e-5f*fabsf(xmin);
        const float hix = xmax + PAD + 1e-5f*fabsf(xmax);
        const float loy = ymin - PAD - 1e-5f*fabsf(ymin);
        const float hiy = ymax + PAD + 1e-5f*fabsf(ymax);
        if (!(hix >= 0.f) || !(lox < (float)p.PW)
            || !(hiy >= 0.f) || !(loy < (float)p.PH)) return false;
        ix0 = lox <= 0.f ? 0 : (int)lox;
        iy0 = loy <= 0.f ? 0 : (int)loy;
        ix1 = hix >= (float)p.PW ? p.PW-1 : (int)hix;
        iy1 = hiy >= (float)p.PH ? p.PH-1 : (int)hiy;
        return ix0 <= ix1 && iy0 <= iy1;
      }

      /*! one thread per triangle: project, box; boxes of <= p.small
          pixels give (triangle, pixel) pairs that are spread over all 32
          lanes of the warp (warp prefix sum): the warp's triangles
          (v0,e1,e2), box origin/width and pair offset in shared memory,
          the pair -> owner lane map as a byte array (each lane fills its
          own range), division by the box width via a float reciprocal */
#ifndef BARNEY_W11C_MINB
# define BARNEY_W11C_MINB 12
#endif
/* w13a WIN: the pair -> owner byte map is built and consumed in windows
   of BARNEY_W13A_WIN pairs per warp (0 = one window of 32*64 pairs as
   w11c). The full map was 8 KB of the block's 16 KB static smem: at 12
   blocks/SM the driver picked a 233 KB smem carveout, leaving ~23 KB of
   L1 for the ray records (ncu: 85% of the ray sectors came from L2) */
#ifndef BARNEY_W13A_WIN
# define BARNEY_W13A_WIN 256
#endif
      __global__ __launch_bounds__(128,BARNEY_W11C_MINB)
      void k_binWarp2(Params p)
      {
        enum { MAXPW = BARNEY_W13A_WIN ? BARNEY_W13A_WIN : 32*64 };   // pairs per warp window
        __shared__ float4  s_tri[128][3];
        __shared__ int4    s_inf[128];      // excl, w, ix0 | iy0 << 16, 1/w
        __shared__ uint8_t s_own[4][MAXPW];
        const uint32_t tri = blockIdx.x*blockDim.x + threadIdx.x;
        const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
        int ix0 = 0, iy0 = 0, ix1 = -1, iy1 = -1;
        int cnt = 0, w = 1;
        if (tri < p.numPrims) {
          const float4 A = __ldg(p.triV + 3*tri+0);
          const float4 B = __ldg(p.triV + 3*tri+1);
          const float4 C = __ldg(p.triV + 3*tri+2);
          s_tri[threadIdx.x][0] = A; s_tri[threadIdx.x][1] = B;
          s_tri[threadIdx.x][2] = C;
          if (pixelBox(p,A,B,C,ix0,iy0,ix1,iy1)) {
            w = ix1-ix0+1;
            const int h = iy1-iy0+1;
            cnt = w*h;
            int bl = p.bigCap;
            if (cnt > p.small && bl) {
              /* w13a BIGL: few big triangles (blobs 4.2M: 25, two of them
                 the ground plane with 22K of the 22.07K pieces): listed
                 instead of cut into pieces; the resolve (gen-0 shade or
                 k_resolve) tests the listed triangles whose box touches
                 its 4x8 pixel block against its own ray */
              const int i = atomicAdd(p.counter+2,1);
              if (i < bl) {
                p.bigList[i] = make_uint4(tri,(uint32_t)ix0 | ((uint32_t)iy0 << 16),
                                          (uint32_t)ix1 | ((uint32_t)iy1 << 16),0u);
                cnt = 0;
              }
            }
            if (cnt > p.small) {
              const int bx0 = ix0 >> 2, by0 = iy0 >> 3;
              const int nbx = (ix1 >> 2) - bx0 + 1, nby = (iy1 >> 3) - by0 + 1;
              const int nb = nbx*nby;
              const int np = (nb + p.piece-1)/p.piece;
              const int base = atomicAdd(p.counter,np);
              if (p.stats) {
                // BN_W11C=2: [2] pieces / [3] count of tris with >= 64 pieces
                if (np >= 64) { atomicAdd(p.stats+2,(unsigned long long)np); atomicAdd(p.stats+3,1ull); }
                else atomicAdd(p.stats+4,1ull);
              }
              if (base + np <= p.pieceCap) {
                for (int k = 0; k < np; k++) {
                  const int st = k*p.piece;
                  const int c = ::min(p.piece,nb-st);
                  p.pieces[base+k] = make_uint4(tri,(uint32_t)st,
                                                (uint32_t)bx0 | ((uint32_t)by0 << 16),
                                                (uint32_t)nbx | ((uint32_t)c << 16));
                }
              } else {
                // piece list full: test the box here (slow but exact)
                const float wz = __uint_as_float((__float_as_uint(A.w)
                                                  | __float_as_uint(B.w))
                                                 & __float_as_uint(C.w));
                for (int iy = iy0; iy <= iy1; iy++)
                  for (int ix = ix0; ix <= ix1; ix++)
                    testSlot(p,A,B,C,wz,tri,slotOf(p,ix,iy));
              }
              cnt = 0;
            }
          }
        }
        int inc = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int v = __shfl_up_sync(~0u,inc,o);
          if (lane >= o) inc += v;
        }
        const int total = __shfl_sync(~0u,inc,31);
        const int excl = inc - cnt;
        s_inf[threadIdx.x] = make_int4(excl,w,ix0 | (iy0 << 16),
                                       __float_as_int(1.f/(float)w));
        if (p.stats && lane == 0) atomicAdd(p.stats+0,(unsigned long long)total);
#if BARNEY_W13A_WIN
        for (int wb = 0; wb < total; wb += MAXPW) {
        __syncwarp();
        {
          const int lo = ::max(excl,wb), hi = ::min(excl+cnt,wb+MAXPW);
          for (int k = lo; k < hi; k++) s_own[wib][k-wb] = (uint8_t)lane;
        }
        __syncwarp();
        const int we = ::min(total,wb+MAXPW);
        for (int k = wb + lane; k < we; k += 32) {
          const int own = (wib << 5) + s_own[wib][k-wb];
#else
        {
        for (int k = 0; k < cnt; k++) s_own[wib][excl+k] = (uint8_t)lane;
        __syncwarp();
        for (int k = lane; k < total; k += 32) {
          const int own = (wib << 5) + s_own[wib][k];
#endif
          const int4 inf = s_inf[own];
          const int li = k - inf.x;
          const int q = (int)(((float)li + 0.5f)*__int_as_float(inf.w));
          const int py = (inf.z >> 16) + q, px = (inf.z & 0xffff) + (li - q*inf.y);
          const float4 A = s_tri[own][0], B = s_tri[own][1], C = s_tri[own][2];
          const float wz = __uint_as_float((__float_as_uint(A.w)
                                            | __float_as_uint(B.w))
                                           & __float_as_uint(C.w));
          testSlot(p,A,B,C,wz,blockIdx.x*blockDim.x + own,slotOf(p,px,py));
        }
        }
      }

      /*! one warp per piece: up to PIECE 4x8 pixel blocks of one triangle */
      __global__ void k_big(Params p)
      {
        const int lane = threadIdx.x & 31;
        const int nw = (gridDim.x*blockDim.x) >> 5;
        const int n = ::min((int)*(volatile int *)p.counter,p.pieceCap);
        for (int w = (blockIdx.x*blockDim.x + threadIdx.x) >> 5; w < n; w += nw) {
          const uint4 pc = p.pieces[w];
          const uint32_t tri = pc.x;
          const float4 A = __ldg(p.triV + 3*tri+0);
          const float4 B = __ldg(p.triV + 3*tri+1);
          const float4 C = __ldg(p.triV + 3*tri+2);
          const float wz = __uint_as_float((__float_as_uint(A.w)
                                            | __float_as_uint(B.w))
                                           & __float_as_uint(C.w));
          const int bx0 = pc.z & 0xffff, by0 = pc.z >> 16;
          const int nbx = pc.w & 0xffff, cnt = pc.w >> 16;
          Edges e; passAll(e);
          if (p.use2d || p.bigSquare) { int a0,a1,a2,a3; pixelBox(p,A,B,C,a0,a1,a2,a3,&e); }
          for (int j = 0; j < cnt; j++) {
            const int idx = (int)pc.y + j;
            const int by = by0 + idx / nbx, bx = bx0 + idx % nbx;
            const int ix = bx*4 + (lane & 3), iy = by*8 + (lane >> 2);
            /* the pixel square [ix,ix+1)x[iy,iy+1) (where its sample
               lies) must touch the projected triangle */
            bool sq = true;
            if (p.bigSquare) {
#pragma unroll
              for (int k = 0; k < 3; k++)
                sq &= fmaf(e.a[k],(float)ix,fmaf(e.b[k],(float)iy,e.c[k]))
                  + fmaxf(e.a[k],0.f) + fmaxf(e.b[k],0.f) >= -e.eps;
            }
            if (sq && ix < p.PW && iy < p.PH
                && (!p.use2d || inside2d(e,p.samples[iy*p.PW + ix])))
              testSlot(p,A,B,C,wz,tri,slotOf(p,ix,iy));
          }
        }
      }

      /*! w13a BIGILP: k_big with the piece's PIECE blocks tested
          side by side (tile map + ray loads of all blocks issued before
          the first test): k_big is latency bound (blobs 4.2M: 22K
          pieces, mostly the ground plane, on ~9.5K warps), each block a
          tileSlot -> ray -> test -> atomic chain */
#ifndef BARNEY_W13A_BIGILP
# define BARNEY_W13A_BIGILP 1
#endif
      __global__ void k_big2(Params p)
      {
        const int lane = threadIdx.x & 31;
        const int nw = (gridDim.x*blockDim.x) >> 5;
        const int n = ::min((int)*(volatile int *)p.counter,p.pieceCap);
        for (int w = (blockIdx.x*blockDim.x + threadIdx.x) >> 5; w < n; w += nw) {
          const uint4 pc = p.pieces[w];
          const uint32_t tri = pc.x;
          const float4 A = __ldg(p.triV + 3*tri+0);
          const float4 B = __ldg(p.triV + 3*tri+1);
          const float4 C = __ldg(p.triV + 3*tri+2);
          const float wz = tieWord(A,B,C);
          const int bx0 = pc.z & 0xffff, by0 = pc.z >> 16;
          const int nbx = pc.w & 0xffff, cnt = pc.w >> 16;
          int slot[PIECE];
          bool ok[PIECE];
#pragma unroll
          for (int j = 0; j < PIECE; j++) {
            const int idx = (int)pc.y + j;
            const int by = by0 + idx / nbx, bx = bx0 + idx % nbx;
            const int ix = bx*4 + (lane & 3), iy = by*8 + (lane >> 2);
            ok[j] = j < cnt && ix < p.PW && iy < p.PH;
            slot[j] = ok[j] ? slotOf(p,ix,iy) : 0;
          }
          vec3f o[PIECE], d[PIECE]; float t1[PIECE];
#pragma unroll
          for (int j = 0; j < PIECE; j++) {
            if (ok[j]) loadRay(p.rays,slot[j],o[j],d[j],t1[j],p.ld256);
          }
#pragma unroll
          for (int j = 0; j < PIECE; j++) {
            float t, u, v;
            if (ok[j] && isect(A,B,C,o[j],d[j],wz,fminf(t1[j],3.402823466e38f),t,u,v))
              atomicMin(p.keys + slot[j],
                        ((unsigned long long)__float_as_uint(t) << 32) | tri);
          }
        }
      }

      /*! hit records exactly as m3q writes them (fused frame, soup hits) */
      /* (w13a BIGL: plus the listed big triangles, W11cIsect.h bigMerge) */
      __global__ void k_resolve(Params p, rtc::TraceInterface::HitRecord *hr,
                                const int2 *tileDescs, const int *tileOrder)
      {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= p.numRays) return;
        const unsigned long long keyStored = p.keys[i];
        unsigned long long key = keyStored;
        vec3f o, d; float t1raw;
        loadRay(p.rays,i,o,d,t1raw);
        if (p.bigCap) {
          const int nBig = ::min(p.counter[2],p.bigCap);
          if (nBig > 0) {
            const int tileID = tileOrder ? tileOrder[i >> 10] : (i >> 10);
            const int2 lo = tileDescs[tileID];
            const int lp = i & 1023, wi = lp >> 5;
            const int bx = lo.x + (wi % 8)*4, by = lo.y + (wi / 8)*8;
            key = bigMerge(p.bigList,nBig,p.triV,bx,by,o,d,
                           fminf(t1raw,3.402823466e38f),key);
          }
        }
        rtc::TraceInterface::HitRecord h;
        h.primID = -1; h.geomID = 0; h.instID = -1; h.tMax = t1raw;
        h.triangleBarycentrics = vec2f(0.f);
        if (key != ~0ull) {
          const uint32_t tri = (uint32_t)key;
          const float4 A = __ldg(p.triV + 3*tri+0);
          const float4 B = __ldg(p.triV + 3*tri+1);
          const float4 C = __ldg(p.triV + 3*tri+2);
          const float wz = __uint_as_float((__float_as_uint(A.w)
                                            | __float_as_uint(B.w))
                                           & __float_as_uint(C.w));
          float t, u, v;
          isect(A,B,C,o,d,wz,3.402823466e38f,t,u,v);
          h.triangleBarycentrics = vec2f(u,v);
          h.primID = (int)tri;
          h.geomID = W8_SOUP_FLAG
            | (p.oneGeom ? 0 : (int)__float_as_uint(A.w));
          h.instID = 0;
          h.tMax = __uint_as_float((uint32_t)(key >> 32));
        }
        hr[i] = h;
        // leave the keys clean for the next frame (k_clear skips them)
        if (p.clearKeys == 2) return;   // w13a FUSE=2: the shade cleans
        if (keyStored != ~0ull) p.keys[i] = ~0ull;
        if (i == 0) p.counter[0] = 0;
      }

      /*! BN_W11C=2: raster records vs m3q records */
      __global__ void k_compare(const rtc::TraceInterface::HitRecord *a,
                                const rtc::TraceInterface::HitRecord *b,
                                int n, unsigned long long *cnt)
      {
        const int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= n) return;
        const auto A = a[i], B = b[i];
        const bool ha = A.primID >= 0, hb = B.primID >= 0;
        if (ha) atomicAdd(cnt+0,1ull);
        if (ha != hb) {
          if (atomicAdd(cnt+1,1ull) < 4)
            printf("w11c diff slot %d: raster prim %d t %g, m3q prim %d t %g\n",
                   i,A.primID,A.tMax,B.primID,B.tMax);
          return;
        }
        if (__float_as_uint(A.tMax) != __float_as_uint(B.tMax)) {
          if (atomicAdd(cnt+2,1ull) < 4)
            printf("w11c t diff slot %d: raster prim %d t %.9g, m3q prim %d t %.9g\n",
                   i,A.primID,A.tMax,B.primID,B.tMax);
          return;
        }
        if (A.primID != B.primID || A.geomID != B.geomID || A.instID != B.instID)
          atomicAdd(cnt+3,1ull);
        else if (__float_as_uint(A.triangleBarycentrics.x)
                 != __float_as_uint(B.triangleBarycentrics.x)
                 || __float_as_uint(A.triangleBarycentrics.y)
                 != __float_as_uint(B.triangleBarycentrics.y))
          atomicAdd(cnt+4,1ull);
      }

      inline int mode()
      {
        static int m = -1;
        if (m < 0) { const char *e = getenv("BN_W11C"); m = e ? atoi(e) : 1; }
        return m;
      }
      inline float maxF()
      {
        static float f = -1.f;
        /* w13a: 7 (was 4): with the w13a raster blobs at 4.5 / 6.1 / 7.0 /
           8.0 tris per ray gains -5.4 / -2.6 / -0.8 / +1.2% vs m3q */
        if (f < 0.f) { const char *e = getenv("BN_W11C_MAXF"); f = e ? (float)atof(e) : BARNEY_W13A_MAXF; }
        return f;
      }
      inline int smallMax()
      {
        static int s = -1;
        if (s < 0) { const char *e = getenv("BN_W11C_SMALL"); s = e ? atoi(e) : 64; }
        s = std::max(0,std::min(s,64));   // k_binWarp2's pair map holds 64 per lane
        return s;
      }

      /*! host: run the raster for the gen-0 launch into hr (numRays hit
          records); false if not eligible (caller launches m3q) */
      inline bool run(rtc::Device *dev, const void *accel, const void *rays,
                      int numRays, rtc::TraceInterface::HitRecord *hr)
      {
        const rtc::w11c::World *w = rtc::w11c::world(accel);
        if (!w) return false;
        const rtc::w11c::Frame &f = rtc::w11c::frame(dev);
        if (!f.valid) return false;
        if ((double)w->numPrims > (double)maxF()*(double)numRays) return false;
        const int ntx = (f.fbW + 31)/32, nty = (f.fbH + 31)/32;
        if (numRays != ntx*nty*1024 || f.numTiles != ntx*nty) return false;
        // M = [dir00 | du | dv] (columns); dir = dir00 + X du + Y dv,
        // X = aspect*(image_u-.5), Y = image_v-.5
        const double c0[3] = {f.dir00[0],f.dir00[1],f.dir00[2]};
        const double c1[3] = {f.du[0],f.du[1],f.du[2]};
        const double c2[3] = {f.dv[0],f.dv[1],f.dv[2]};
        auto cr = [](const double *a, const double *b, double *r)
        { r[0]=a[1]*b[2]-a[2]*b[1]; r[1]=a[2]*b[0]-a[0]*b[2]; r[2]=a[0]*b[1]-a[1]*b[0]; };
        double r0[3], r1[3], r2[3];
        cr(c1,c2,r0); cr(c2,c0,r1); cr(c0,c1,r2);
        const double det = c0[0]*r0[0]+c0[1]*r0[1]+c0[2]*r0[2];
        if (!(fabs(det) > 0.)) return false;
        const double rw = f.region[2]-f.region[0], rh = f.region[3]-f.region[1];
        if (!(rw != 0.) || !(rh != 0.)) return false;
        const double aspect = f.fbW/(double)f.fbH;
        Params p;
        p.triV = w->triV; p.numPrims = w->numPrims; p.oneGeom = w->oneGeom;
        p.lx = f.lens[0]; p.ly = f.lens[1]; p.lz = f.lens[2];
        p.m0x = r0[0]/det; p.m0y = r0[1]/det; p.m0z = r0[2]/det;
        p.m1x = r1[0]/det; p.m1y = r1[1]/det; p.m1z = r1[2]/det;
        p.m2x = r2[0]/det; p.m2y = r2[1]/det; p.m2z = r2[2]/det;
        // X/aspect + .5 = image_u = lo + ndc*(hi-lo), px = ndc*W
        p.kx = (float)(f.fbW/(aspect*rw));
        p.ox = (float)((0.5 - f.region[0])*f.fbW/rw);
        p.ky = (float)(f.fbH/rh);
        p.oy = (float)((0.5 - f.region[1])*f.fbH/rh);
        p.PW = ntx*32; p.PH = nty*32; p.ntx = ntx;
        p.numRays = numRays;
        p.small = smallMax();
        p.rays = (const uint4 *)rays;
        // scratch slot 1: keys + tile map + counter; slot 2: pieces
        const size_t kb = (size_t)numRays*8, tb = ((size_t)ntx*nty*4 + 255) & ~(size_t)255;
        const size_t sb = (size_t)p.PW*p.PH*sizeof(float2);
        static int bigl = -1;
        if (bigl < 0) { const char *e = getenv("BN_W13A_BIGL"); bigl = e ? atoi(e) : BARNEY_W13A_BIGL; }
        // <= 32: the gen-0 shade reads the list one entry per lane
        bigl = std::max(0,std::min(bigl,32));
        p.bigCap = bigl;
        const size_t bigB = (size_t)std::max(bigl,1)*sizeof(uint4);
        uint8_t *s1 = (uint8_t *)dev->getTraceScratch(kb + tb + 256 + sb + bigB,1);
        p.bigList = (uint4 *)(s1 + kb + tb + 256 + sb);
        p.keys = (unsigned long long *)s1;
        p.tileSlot = (const int *)(s1 + kb);
        p.counter = (int *)(s1 + kb + tb);
        p.samples = (float2 *)(s1 + kb + tb + 256);
        static int u2 = -1;
        if (u2 < 0) { const char *e = getenv("BN_W11C_2D"); u2 = e ? atoi(e) : 0; }
        p.use2d = u2;
        static int l8 = -1;
        if (l8 < 0) { const char *e = getenv("BN_W11C_LD256"); l8 = e ? atoi(e) : 1; }
        p.ld256 = l8;
        p.pieceCap = 1 << 22;
        p.pieces = (uint4 *)dev->getTraceScratch((size_t)p.pieceCap*sizeof(uint4),2);
        static unsigned long long *d_stats = 0;
        p.stats = 0;
        if (mode() == 2) {
          if (!d_stats) cudaMalloc(&d_stats,8*sizeof(unsigned long long));
          cudaMemsetAsync(d_stats,0,8*sizeof(unsigned long long),dev->stream);
          p.stats = d_stats;
        }
        cudaStream_t s = dev->stream;
        static int pc = -1;
        if (pc < 0) { const char *e = getenv("BN_W11C_PIECE"); pc = e ? atoi(e) : BARNEY_W11C_PIECE; }
        p.piece = pc;
        static float pd = -1.f;
        if (pd < 0.f) { const char *e = getenv("BN_W11C_PAD"); pd = e ? (float)atof(e) : 0.01f; }
        p.pad = pd;
        static int bsq = -1;
        if (bsq < 0) { const char *e = getenv("BN_W11C_BIGSQ"); bsq = e ? atoi(e) : 0; }
        p.bigSquare = bsq;
        // keys and the piece counter are left clean by k_resolve; clear
        // them only when the buffer is new (or the stats mode reads them)
        // ... and only while the slot-1 layout is unchanged: keys [0,kb),
        // tile map, counter all move with numRays / the tile grid, so a
        // resize that fits the old buffer would otherwise read stale tile
        // slots as keys and a stale key as the counter (w11c verify)
        static const void *cleanKeys = 0;
        static size_t cleanBytes = 0, cleanKb = 0, cleanTb = 0;
        const size_t s1Bytes = dev->traceScratchBytes[1];
        p.clearKeys = (cleanKeys != (const void *)p.keys
                       || cleanBytes != s1Bytes
                       || cleanKb != kb || cleanTb != tb
                       || p.use2d) ? 1 : 0;
        cleanKeys = (const void *)p.keys; cleanBytes = s1Bytes;
        cleanKb = kb; cleanTb = tb;
        const int nc = (p.clearKeys || p.use2d) ? std::max(numRays,f.numTiles) : f.numTiles;
        k_clear<<<(nc+255)/256,256,0,s>>>(p,f.tileDescs,f.tileLaunchOrder,f.numTiles);
        k_binWarp2<<<(p.numPrims+127)/128,128,0,s>>>(p);
        static int nsm = 0;
        if (!nsm) {
          int d; cudaGetDevice(&d);
          cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,d);
        }
        static int bb = -1;
        // (w13a BIGL: k_big2 only sees the list's overflow, normally
        //  nothing: a small grid launches faster)
        if (bb < 0) { const char *e = getenv("BN_W11C_BIGB"); bb = e ? atoi(e) : (p.bigCap ? 2 : 8); }
        static int fz = -1;
        if (fz < 0) { const char *e = getenv("BN_W13A_FUSE"); fz = e ? atoi(e) : BARNEY_W13A_FUSE; }
        static int bilp = -1;
        if (bilp < 0) { const char *e = getenv("BN_W13A_BIGILP"); bilp = e ? atoi(e) : BARNEY_W13A_BIGILP; }
        if (bilp && !p.use2d && !p.bigSquare && p.piece == PIECE)
          k_big2<<<nsm*bb,256,0,s>>>(p);
        else
          k_big<<<nsm*bb,256,0,s>>>(p);
        static int np = 0;
        if (p.stats)
          cudaMemcpyAsync(&np,p.counter,sizeof(int),cudaMemcpyDeviceToHost,s);
        rtc::w11c::Frame &fw = rtc::w11c::frame(dev);
        fw.fusedPending = false;
        if (BARNEY_W13A_FUSE && fz && !p.stats && mode() == 1) {
          // w13a: the gen-0 fused shade reads the keys (shadeRays.cu);
          // BN_W13A_FUSE=2: k_resolve too (keys kept), the shade checks
          // its resolve against the hit records and prints mismatches
          fw.fusedPending = true;
          fw.keys = p.keys; fw.triV = p.triV; fw.counter = p.counter;
          fw.oneGeom = p.oneGeom | (fz == 2 ? 0x80000000u : 0u);
          fw.bigList = p.bigList; fw.bigCap = p.bigCap;
          if (fz == 2) {
            p.clearKeys = 2;   // k_resolve: leave keys for the shade
            k_resolve<<<(numRays+255)/256,256,0,s>>>(p,hr,f.tileDescs,f.tileLaunchOrder);
          }
        } else
        k_resolve<<<(numRays+255)/256,256,0,s>>>(p,hr,f.tileDescs,f.tileLaunchOrder);
        if (p.stats) {
          unsigned long long h[5];
          cudaMemcpyAsync(h,p.stats,sizeof(h),cudaMemcpyDeviceToHost,s);
          cudaStreamSynchronize(s);
          printf("#w11c stats: prims %u smallPairs %llu pieces %d: huge tris %llu"
                 " with %llu pieces, other big tris %llu\n",
                 p.numPrims,h[0],np,h[3],h[2],h[4]);
        }
        return true;
      }

      /*! BN_W11C=2: compare (after the m3q launch) and print */
      inline void compare(rtc::Device *dev,
                          const rtc::TraceInterface::HitRecord *mine,
                          const rtc::TraceInterface::HitRecord *ref, int n)
      {
        static unsigned long long *d_cnt = 0;
        if (!d_cnt) cudaMalloc(&d_cnt,8*sizeof(unsigned long long));
        cudaMemsetAsync(d_cnt,0,8*sizeof(unsigned long long),dev->stream);
        k_compare<<<(n+255)/256,256,0,dev->stream>>>(mine,ref,n,d_cnt);
        unsigned long long h[8];
        cudaMemcpyAsync(h,d_cnt,sizeof(h),cudaMemcpyDeviceToHost,dev->stream);
        cudaStreamSynchronize(dev->stream);
        printf("#w11c compare: rays %d rasterHits %llu hitMissDiff %llu tDiff %llu "
               "tieDiff %llu baryDiff %llu\n",n,h[0],h[1],h[2],h[3],h[4]);
      }
    }
  }
}
