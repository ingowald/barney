// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* 4-wide BVH node for the triangles-only traverse kernel (split mode 3).
   One 128-byte node = one cache line: the 4 children's boxes in SoA
   order (so one node visit is 7 float4 loads from one line, versus a
   dependent load per 2 children in the binary tree), plus 4 child refs:
   - inner child: index of its wide node (< EMPTY)
   - leaf: LEAF | count << OFS_BITS | offset into the BVH-ordered prims
   - EMPTY: unused slot */
#pragma once

#include <stdint.h>

namespace BARNEY_NS {
  namespace rtc {

    struct alignas(128) WideNode4 {
      enum : uint32_t {
        LEAF     = 0x80000000u,
        OFS_BITS = 27,
        MAX_LEAF = 15,
        EMPTY    = 0x7fffffffu
      };
      float    lo[3][4];   // [axis][child]
      float    hi[3][4];
      uint32_t ref[4];
      uint32_t pad[4];
    };
    static_assert(sizeof(WideNode4) == 128, "WideNode4 must be one cache line");

    /*! quantized 4-wide node, 64 bytes (half a line): child boxes as
        8-bit offsets from 'origin' in steps of 2^exp[axis] (an exact
        power of two, so lo = fmaf(q,2^e,origin) is computed identically
        at build and traversal time); boxes are rounded outward and the
        build verifies the decoded box contains the original. */
    struct alignas(64) WideNode4Q {
      float    origin[3];  // bytes  0..11
      int8_t   exp[3];     //       12..14
      uint8_t  pad0;
      uint32_t ref[4];     //       16..31, as WideNode4::ref
      uint8_t  lo[3][4];   //       32..43, [axis][child]
      uint8_t  hi[3][4];   //       44..55
      uint32_t pad1[2];
    };

/* quantized nodes measured slower on GB200 (5.80 vs 5.51 ms/frame,
   blobs): less memory traffic, but more decode ALU and looser boxes */
#ifndef BARNEY_WIDE_QUANT
# define BARNEY_WIDE_QUANT 0
#endif
#if BARNEY_WIDE_QUANT
    using WideNode = WideNode4Q;
#else
    using WideNode = WideNode4;
#endif
    static_assert(sizeof(WideNode4Q) == 64, "WideNode4Q must be 64 bytes");

/* w4a: 64-byte quantized copy of the wide BVH, walked only by the m3
   kernel (traverseWide4 without cut/filter); every other walk keeps the
   128-byte WideNode4 array (same node indices, same refs). Chunk c (16 B)
   of node i is stored at slot c ^ (i & 3) (bank swizzle):
     c0: ref0 ref1 lo.x hi.x   c1: ref2 ref3 lo.y hi.y
     c2: lo.z hi.z scale.x scale.y   c3: origin.xyz scale.z
   (refs share chunks with plane words: a refs-only chunk was loaded
   by ptxas only after the box test, a second load round trip)
   lo/hi words hold one byte per child. scale = 2^(e+15), step = 2^e.
   Decode (traversal): F = float(0x3F80 q<<8 00) = 1 + q*2^-15 (one
   PRMT), t = F*R + C with R = scale*rcp, C = (origin-o)*rcp - R, i.e.
   t = (origin + q*2^e - o)*rcp. Near/far plane per axis chosen once per
   node by the ray's sign (no min/max slab ordering); empty slots are
   lo=255 hi=0 on every axis (near > far: always a miss). */
#ifndef BARNEY_W4A_QNODE
/* p4a: off with BARNEY_WIDE_QUANT (the 128-byte WideNode4 is then the
   64-byte WideNode4Q: the quantize / relayout code would misread it) */
# define BARNEY_W4A_QNODE (BARNEY_WIDE_QUANT ? 0 : 1)
#endif
#if BARNEY_W4A_QNODE && BARNEY_WIDE_QUANT
# error "BARNEY_W4A_QNODE needs BARNEY_WIDE_QUANT 0 (it quantizes the 128-byte WideNode4)"
#endif
/* QOFS 1: c3 holds origin' = origin - scale (rounded down), so the
   traversal's C = (origin' - o)*rcp needs no subtraction of R (decode
   coordinate = F*scale + origin', verified at build time).
   Q256 1: the node is read as two 256-bit loads (c0c1 | c2c3), the
   32-byte halves swapped by bit 1 of the node index (instead of four
   128-bit loads, chunks swizzled by node & 3); 2 (default): two 256-bit
   loads, no swizzle (one IMAD.WIDE, immediate offsets): measured faster
   than both swizzles (4.2M 2.128 vs 2.161 / 2.153 ms) */
#ifndef BARNEY_W4A_QOFS
# define BARNEY_W4A_QOFS 1
#endif
/* QFINE 1 (needs QOFS): the grid step is ext/255 (any float) instead of
   the next power of two: tighter boxes (R = scale*rcp is then rounded) */
#ifndef BARNEY_W4A_QFINE
# define BARNEY_W4A_QFINE 1
#endif
#ifndef BARNEY_W4A_Q256
# define BARNEY_W4A_Q256 2
#endif
    /*! storage slot of 16-byte chunk c of quantized node i */
#if defined(__CUDACC__)
    inline __host__ __device__
#else
    inline
#endif
    uint32_t wideQSlot16(uint32_t c, uint32_t i)
    {
      // Q256 1: 32-byte halves swapped by bit 1 of the index (bit 0 is
      // already the node's half of the 128-byte line); 2: not swizzled
      return BARNEY_W4A_Q256 == 2 ? c
        :    BARNEY_W4A_Q256      ? (c ^ (i & 2u)) : (c ^ (i & 3u));
    }
    struct alignas(64) WideNode4Q2 {
      uint4 c[4];
    };
    static_assert(sizeof(WideNode4Q2) == 64, "WideNode4Q2 must be 64 bytes");

/* bank-swizzled storage of WideNode4: the node is four 32-byte chunks
   (lo.xy | lo.z hi.x | hi.yz | ref pad), and chunk c of node i is stored
   at slot c ^ (i & 3). Without it every lane of a warp reads the same
   offset of a different node, the loads hit the same L1 data banks and
   GB200 serializes them (one data-pipe wavefront per active lane;
   tcrt/sol/solmodel/l1bench: 2.8x slower gathers). Read with four
   256-bit loads.
   Mode 1 (32-byte chunks, 256-bit loads) was 3% slower per frame
   (fewer load instructions, but only 4 slots); mode 2 (16-byte chunks
   rotated by node & 7, 128-bit loads) is 1-2% faster on blobs, alpha
   and every user-geometry scene (round 11). */
#ifndef BARNEY_WIDE_SWZ
# define BARNEY_WIDE_SWZ 2
#endif
#if BARNEY_WIDE_QUANT
# undef BARNEY_WIDE_SWZ
# define BARNEY_WIDE_SWZ 0
#endif
    /*! storage slot (16-byte units) of 16-byte chunk c of node 'node':
        BARNEY_WIDE_SWZ 1 = 32-byte chunks rotated by node & 3 (read with
        256-bit loads), 2 = 16-byte chunks rotated by node & 7 (read with
        128-bit loads) */
#if defined(__CUDACC__)
    inline __host__ __device__
#else
    inline
#endif
    uint32_t wideSlot16(uint32_t c, uint32_t node)
    {
      return BARNEY_WIDE_SWZ == 1 ? ((((c >> 1) ^ (node & 3u)) << 1) | (c & 1u))
        :    BARNEY_WIDE_SWZ == 2 ? (c ^ (node & 7u))
        :    c;
    }

#if defined(__CUDACC__)
    /*! one node's child boxes and refs (SoA, [child]) */
    struct WideChildren {
      float4 lx, ly, lz, hx, hy, hz;
      uint4  rr;
    };
    __device__ __forceinline__ void ldg256(const float *p, float4 &a, float4 &b)
    {
      asm("ld.global.nc.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
          : "=f"(a.x),"=f"(a.y),"=f"(a.z),"=f"(a.w),
            "=f"(b.x),"=f"(b.y),"=f"(b.z),"=f"(b.w)
          : "l"(p));
    }
    __device__ __forceinline__
    WideChildren loadWide(const WideNode4 *nodes, uint32_t idx)
    {
      WideChildren c;
# if BARNEY_WIDE_SWZ == 2
      const uintptr_t base = (uintptr_t)(nodes + idx);
      const uint32_t  s    = (idx & 7u) << 4;
      auto at = [&](uint32_t c) { return (const float4 *)(base | (s ^ (c << 4))); };
      c.lx = __ldg(at(0)); c.ly = __ldg(at(1)); c.lz = __ldg(at(2));
      c.hx = __ldg(at(3)); c.hy = __ldg(at(4)); c.hz = __ldg(at(5));
      c.rr = __ldg((const uint4 *)at(6));
# elif BARNEY_WIDE_SWZ
      const uintptr_t base = (uintptr_t)(nodes + idx);
      const uint32_t  s    = (idx & 3u) << 5;
      float4 refs, pad;
      ldg256((const float *)(base | (s ^ 0x00)),c.lx,c.ly);
      ldg256((const float *)(base | (s ^ 0x20)),c.lz,c.hx);
      ldg256((const float *)(base | (s ^ 0x40)),c.hy,c.hz);
      ldg256((const float *)(base | (s ^ 0x60)),refs,pad);
      c.rr = make_uint4(__float_as_uint(refs.x),__float_as_uint(refs.y),
                        __float_as_uint(refs.z),__float_as_uint(refs.w));
# else
      const float4 *np = (const float4 *)(nodes + idx);
      c.lx = __ldg(np+0); c.ly = __ldg(np+1); c.lz = __ldg(np+2);
      c.hx = __ldg(np+3); c.hy = __ldg(np+4); c.hz = __ldg(np+5);
      c.rr = __ldg((const uint4 *)(np+6));
# endif
      return c;
    }
# if BARNEY_WIDE_SWZ == 1
    /*! w2c (BARNEY_W2C_TIE): loadWide with the zero pad of the refs
        chunk returned as zw = pad & (one word of every other load), an
        exact +0 the caller adds to -o*rcp: every slab FFMA then depends
        on all four 256-bit loads, so ptxas cannot sink the refs load
        below the first FFMAs (a second load round trip per visit) */
    __device__ __forceinline__
    void loadWideTie(const WideNode4 *nodes, uint32_t idx,
                     WideChildren &c, float &zw)
    {
      const uintptr_t base = (uintptr_t)(nodes + idx);
      const uint32_t  s    = (idx & 3u) << 5;
      float4 refs, pad;
      ldg256((const float *)(base | (s ^ 0x00)),c.lx,c.ly);
      ldg256((const float *)(base | (s ^ 0x20)),c.lz,c.hx);
      ldg256((const float *)(base | (s ^ 0x40)),c.hy,c.hz);
      ldg256((const float *)(base | (s ^ 0x60)),refs,pad);
      c.rr = make_uint4(__float_as_uint(refs.x),__float_as_uint(refs.y),
                        __float_as_uint(refs.z),__float_as_uint(refs.w));
      zw = __uint_as_float(__float_as_uint(pad.x)
                           & (__float_as_uint(c.lx.x) | __float_as_uint(c.lz.x)
                              | __float_as_uint(c.hy.x)));
    }
# endif
    /*! loadWide with the slabs ordered by the ray's octant: lx/ly/lz get
        the near planes, hx/hy/hz the far ones. on{x,y,z} = byte offset of
        the near plane's float4 within the node (wideOctOffsets), so the
        box test needs no min/max per slab pair. Same loads as loadWide */
    __device__ __forceinline__
    void wideOctOffsets(float rx, float ry, float rz,
                        uint32_t &onx, uint32_t &ony, uint32_t &onz)
    {
      onx = rx < 0.f ? 48u : 0u;            // float4 3 (hx) or 0 (lx)
      ony = ry < 0.f ? 64u : 16u;           //        4 (hy) or 1 (ly)
      onz = rz < 0.f ? 80u : 32u;           //        5 (hz) or 2 (lz)
    }
    __device__ __forceinline__
    WideChildren loadWideOct(const WideNode4 *nodes, uint32_t idx,
                             uint32_t onx, uint32_t ony, uint32_t onz)
    {
      WideChildren c;
      const uintptr_t base = (uintptr_t)(nodes + idx);
# if BARNEY_WIDE_SWZ == 2
      const uint32_t  s    = (idx & 7u) << 4;
# else
      const uint32_t  s    = 0;
# endif
      auto at = [&](uint32_t ofs) { return (const float4 *)(base | (s ^ ofs)); };
      c.lx = __ldg(at(onx)); c.ly = __ldg(at(ony)); c.lz = __ldg(at(onz));
      c.hx = __ldg(at(48u - onx)); c.hy = __ldg(at(80u - ony)); c.hz = __ldg(at(112u - onz));
      c.rr = __ldg((const uint4 *)at(96u));
      return c;
    }
#endif

  }
}
