// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! w11c/w13a: the ray raster's triangle test (= tri::intersectMTtie with
    tri::triAccept, BARNEY_W9A_TRI 1: bit-identical t/u/v), shared by the
    raster kernels (W11cRaster.h) and, w13a FUSE, by the gen-0 fused
    shade, which resolves the raster's 64-bit keys itself (no k_resolve) */
#pragma once

/* w13a BIGL: listed big triangles (resolved per pixel block) instead of
   k_big pieces, up to this many per frame (0 = off; env BN_W13A_BIGL) */
#ifndef BARNEY_W13A_BIGL
# define BARNEY_W13A_BIGL 32
#endif

namespace BARNEY_NS {
  namespace native {
    namespace w11c {
#ifdef __CUDACC__
      __device__ __forceinline__ float rcpApprox(float x)
      { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

      /*! = tri::intersectMTtie with tri::triAccept (BARNEY_W9A_TRI 1) */
      __device__ __forceinline__
      bool isect(const float4 &V0, const float4 &E1, const float4 &E2,
                 const vec3f &o, const vec3f &d, float wz, float t1,
                 float &t, float &u, float &v)
      {
        const vec3f e1(E1.x,E1.y,E1.z), e2(E2.x,E2.y,E2.z);
        auto dt = [](const vec3f &a, const vec3f &b)
        { return fmaf(a.z,b.z,fmaf(a.x,b.x,a.y*b.y)); };
        const vec3f pv(fmaf(d.y,e2.z,-fmaf(e2.y,d.z,wz)),
                       fmaf(d.z,e2.x,-fmaf(e2.z,d.x,wz)),
                       fmaf(d.x,e2.y,-fmaf(e2.x,d.y,wz)));
        const float det = dt(e1,pv);
        const float inv = rcpApprox(det);
        const vec3f tv(o.x - V0.x, o.y - V0.y, o.z - V0.z);
        u = dt(tv,pv) * inv;
        const vec3f qv(fmaf(tv.y,e1.z,-fmaf(e1.y,tv.z,wz)),
                       fmaf(tv.z,e1.x,-fmaf(e1.z,tv.x,wz)),
                       fmaf(tv.x,e1.y,-fmaf(e1.x,tv.y,wz)));
        v = dt(d,qv) * inv;
        t = dt(e2,qv) * inv;
        return (u >= 0.f) & (v >= 0.f) & (u+v <= 1.f) & (t > 0.f) & (t < t1);
      }
      /*! the traversal's direction fixups (traceRays.dev.cu) */
      __device__ __forceinline__ void fixDir(vec3f &d)
      {
        if (d.x == 0.f) d.x = 1e-6f;
        if (d.y == 0.f) d.y = 1e-6f;
        if (d.z == 0.f) d.z = 1e-6f;
        if (fabsf(d.x) < 1e-6f) d.x = 1e-6f;
        if (fabsf(d.y) < 1e-6f) d.y = 1e-6f;
        if (fabsf(d.z) < 1e-6f) d.z = 1e-6f;
      }
      /*! the (W8) soup triangle's tie word, as the leaf test uses it */
      __device__ __forceinline__ float tieWord(const float4 &A, const float4 &B,
                                               const float4 &C)
      {
        return __uint_as_float((__float_as_uint(A.w) | __float_as_uint(B.w))
                               & __float_as_uint(C.w));
      }
      /*! w13a BIGL: closest of key (t bits << 32 | slot, as the raster's
          atomicMin) and the listed big triangles whose pixel box touches
          the 4x8 block at (bx,by) (warp-uniform in the callers: a warp
          is one block), tested against this ray: the same min as the
          pieces' atomicMin would leave */
      __device__ __forceinline__
      unsigned long long bigMerge(const uint4 *list, int n, const float4 *triV,
                                  int bx, int by, const vec3f &o, vec3f d,
                                  float t1, unsigned long long key)
      {
        if (__activemask() == ~0u) {
          /* full warp (always, in the callers): lane l reads entry l of
             each 32-entry window, one ballot picks the entries touching
             the block (warp-uniform), only those are tested */
          const int lane = threadIdx.x & 31;
          for (int b0 = 0; b0 < n; b0 += 32) {
            bool ov = false;
            uint32_t tri = 0;
            if (b0 + lane < n) {
              const uint4 e = __ldg(list + b0 + lane);
              const int x0 = e.y & 0xffff, y0 = e.y >> 16;
              const int x1 = e.z & 0xffff, y1 = e.z >> 16;
              ov = !(x0 > bx+3 || x1 < bx || y0 > by+7 || y1 < by);
              tri = e.x;
            }
            unsigned m = __ballot_sync(~0u,ov);
            while (m) {
              const int l = __ffs(m)-1; m &= m-1;
              const uint32_t tl = __shfl_sync(~0u,tri,l);
              const float4 *tv = triV + 3*tl;
              const float4 A = __ldg(tv+0), B = __ldg(tv+1), C = __ldg(tv+2);
              float t, u, v;
              if (isect(A,B,C,o,d,tieWord(A,B,C),t1,t,u,v)) {
                const unsigned long long k
                  = ((unsigned long long)__float_as_uint(t) << 32) | tl;
                key = k < key ? k : key;
              }
            }
          }
          return key;
        }
        for (int b = 0; b < n; b++) {
          const uint4 e = __ldg(list + b);
          const int x0 = e.y & 0xffff, y0 = e.y >> 16;
          const int x1 = e.z & 0xffff, y1 = e.z >> 16;
          if (x0 > bx+3 || x1 < bx || y0 > by+7 || y1 < by) continue;
          const float4 *tv = triV + 3*e.x;
          const float4 A = __ldg(tv+0), B = __ldg(tv+1), C = __ldg(tv+2);
          float t, u, v;
          if (isect(A,B,C,o,d,tieWord(A,B,C),t1,t,u,v)) {
            const unsigned long long k
              = ((unsigned long long)__float_as_uint(t) << 32) | e.x;
            key = k < key ? k : key;
          }
        }
        return key;
      }
      /*! w13a BIGL, gen-0 shade: the block's overlap mask over the list
          (one entry per lane, n <= 32), computed up front (hoisted with
          the key load: no dependent loads left for after the ray) */
      __device__ __forceinline__
      unsigned bigMask(const uint4 *list, const int *count, int cap,
                       int bx, int by, uint32_t &tri)
      {
        const int lane = threadIdx.x & 31;
        int n;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(n) : "l"(count));
        n = ::min(n,cap);
        bool ov = false;
        tri = 0;
        if (lane < n) {
          const uint4 e = __ldg(list + lane);
          const int x0 = e.y & 0xffff, y0 = e.y >> 16;
          const int x1 = e.z & 0xffff, y1 = e.z >> 16;
          ov = !(x0 > bx+3 || x1 < bx || y0 > by+7 || y1 < by);
          tri = e.x;
        }
        return __ballot_sync(~0u,ov);
      }
      __device__ __forceinline__
      unsigned long long bigMergeMask(unsigned m, uint32_t tri, const float4 *triV,
                                      const vec3f &o, const vec3f &d,
                                      float t1, unsigned long long key)
      {
        while (m) {
          const int l = __ffs(m)-1; m &= m-1;
          const uint32_t tl = __shfl_sync(~0u,tri,l);
          const float4 *tv = triV + 3*tl;
          const float4 A = __ldg(tv+0), B = __ldg(tv+1), C = __ldg(tv+2);
          float t, u, v;
          if (isect(A,B,C,o,d,tieWord(A,B,C),t1,t,u,v)) {
            const unsigned long long k
              = ((unsigned long long)__float_as_uint(t) << 32) | tl;
            key = k < key ? k : key;
          }
        }
        return key;
      }
#endif
    }
  }
}
