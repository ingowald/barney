// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifndef BN_AMR_STAT
# define BN_AMR_STAT(i,n)   /* counters: rtcore/cuda/TraceInterface.h */
#endif

#include "native/amr/BlockStructuredField.h"
#include "native/volume/MCAccelerator.h"
#include "native/common/CuBQL.h"
#include "cuBQL/traversal/fixedBoxQuery.h"

namespace BARNEY_NS {
  namespace native {
    
    struct BlockStructuredField;
  
    /*! a block structured amr scalar field, with a CuBQL bvh sampler */
    struct BlockStructuredCuBQLSampler : public SpatialFieldSampler {
#if BARNEY_RTC_CPU
      /*! cuBQL's host-side builder can only build binary BVHes */
      using bvh_t  = cuBQL::BinaryBVH<float,3>;
#else
      enum { BVH_WIDTH = 4 };
      using bvh_t  = cuBQL::WideBVH<float,3,BVH_WIDTH>;
#endif
      using node_t = typename bvh_t::Node;
    
      /*! direct block lookup for fields whose blocks are all B^3 bricks
          aligned to multiples of B in their level's index space (e.g.
          Chombo): open-addressing hash (level, brick) -> block id. A
          sample visits the 2x2x2 cells around P on each level -- the same
          (block, cell, weight) contributions as the BVH box query. With
          proper nesting (every fine brick's parent brick exists) a level
          without any of its 8 cells ends the level loop. */
      struct Lut {
        const uint4 *table = 0;   // x,y = key lo/hi (0xffffffff hi = empty), z = block, w = scalar offset
        uint32_t mask = 0;
        int      log2B = 0;
        int      numLevels = 0;
        int      nested = 0;
        /*! which levels to visit. Leaf-only AMR (e.g. LAVA: no coarse
            data under fine boxes) has ~1 level with stencil cells at a
            point, but the level loop probed all of them (NASA: 10 levels,
            18 lookups per sample, 95% misses). Two steps:
            1. level mask tree (lmask): a top grid of level-0 cells (origin
               -1), split into F^3 children (F = 1 << lmLog2F) where more
               than one level can reach (BARNEY_AMR_LMASK = depth, default
               1). A leaf: bits 0..15 = levels whose dilated blocks overlap
               it, 16..19 = hint level (most block volume), bit 20 = hint
               valid, 21..30 = levels whose blocks (undilated) overlap it.
               Entries with bit 31 set: entry index of the child grid.
            2. sub-cell masks (sub): the brick containing P (hint level
               first, then the other containing levels) gives, for P's
               4^3 sub-cell, the exact set of levels whose dilated blocks
               overlap it -- 1.18 levels per sample (1.05 have data).
            Levels are still visited in ascending order: same sums. */
        const uint32_t *lmask = 0;
        vec3i    lmDims;
        int      lmLog2F = 3;
        /*! per block (entry z = block id): 4^3 sub-cells of 2^3 cells, the
            levels whose stencil can reach a point in each */
        const uint16_t *sub = 0;
        /*! per block: the scalar offsets of itself and its 7 same-level
            neighbours towards +x,+y,+z (index dx | dy<<1 | dz<<2; ~0u =
            none): a 2x2x2 stencil straddling brick faces reads them
            instead of probing the hash once per brick */
        const uint4 *nbr = 0;
      };
      struct DD : public BlockStructuredField::DD {
#if RTC_DEVICE_CODE
        inline __rtc_device float sample(vec3f P, bool dbg = false) const;
        /*! scalar offset of the block on (L, brick), ~0u if none; blk =
            its block id (on a hit) */
        inline __rtc_device uint32_t lookup(int L, vec3i brick, uint32_t &blk) const;
        /*! levels with possible stencil data at logical (level-0 cell) P */
        inline __rtc_device uint32_t levelMask(vec3f logicalP) const;

#endif
        bvh_t bvh;
        Lut   lut;
      };
      DD getDD();

      /*! per-device data - parent store the bs-amr field, we just store the
        bvh nodes */
      // struct PLD {
        bvh_t bvh = { 0,0 };
        Lut   lut;
      void buildLut(Device *device);

      BlockStructuredCuBQLSampler(BlockStructuredField *mesh);
    
      /*! builds the string that allows for properly matching optix
        device progs for this type */
      inline static std::string typeName() { return "BlockStructured_CuBQL"; }

      void build() override;

      BlockStructuredField *const field;
      Device               *const device;
      // const DevGroup::SP devices;
    };
  
    struct BlockStructuredSamplerPTD {
      inline __rtc_device BlockStructuredSamplerPTD(const BlockStructuredCuBQLSampler::DD *field)
        : field(field)
      {}
#if RTC_DEVICE_CODE
      inline __rtc_device void visitBrick(vec3f P, int primID)
      {
        field->addBasisFunctions(sumWeightedValues,sumWeights,primID,P);
      }
#endif
      const BlockStructuredCuBQLSampler::DD *const field;
    
      float sumWeights = 0.f;
      float sumWeightedValues = 0.f;
    };
  
#if RTC_DEVICE_CODE
#endif
    /*! key of brick b on level L: (L << 60 | b.x << 40 | b.y << 20 | b.z)
        as two 32-bit halves, and its hash -- 32-bit arithmetic only (the
        host table builder uses the same functions) */
    inline __rtc_both uint32_t amrLutKeyLo(vec3i b)
    { return ((uint32_t)b.y << 20) | (uint32_t)b.z; }
    inline __rtc_both uint32_t amrLutKeyHi(int L, vec3i b)
    { return ((uint32_t)L << 28) | ((uint32_t)b.x << 8) | ((uint32_t)b.y >> 12); }
    inline __rtc_both uint32_t amrLutHash(int L, vec3i b)
    {
      uint32_t h = (uint32_t)b.x * 0x9E3779B1u ^ (uint32_t)b.y * 0x85EBCA77u
        ^ (uint32_t)b.z * 0xC2B2AE3Du ^ (uint32_t)L * 0x27D4EB2Fu;
      h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
      return h;
    }
#if RTC_DEVICE_CODE
    inline __rtc_device
    uint32_t BlockStructuredCuBQLSampler::DD::lookup(int L, vec3i b, uint32_t &blk) const
    {
      const uint32_t klo = amrLutKeyLo(b), khi = amrLutKeyHi(L,b);
      uint32_t h = amrLutHash(L,b) & lut.mask;
      BN_AMR_STAT(7,1);
      while (true) {
        const uint4 e = __ldg(&lut.table[h]);
        if (e.x == klo && e.y == khi) { blk = e.z; return e.w; }
        if (e.y == 0xffffffffu) return ~0u;
        h = (h + 1) & lut.mask;
      }
    }

    inline __rtc_device
    uint32_t BlockStructuredCuBQLSampler::DD::levelMask(vec3f q) const
    {
      q = q + vec3f(1.f);
      const vec3f fl(floorf(q.x),floorf(q.y),floorf(q.z));
      const vec3i c(fl);
      if (c.x < 0 || c.y < 0 || c.z < 0
          || c.x >= lut.lmDims.x || c.y >= lut.lmDims.y || c.z >= lut.lmDims.z)
        return 0u;
      uint32_t e = __ldg(&lut.lmask[c.x + lut.lmDims.x*(c.y + lut.lmDims.y*c.z)]);
      const int F = 1 << lut.lmLog2F;
      const float fF = float(F);
      vec3f f = (q - fl) * fF;
      while (e & 0x80000000u) {
        const vec3i k(min(int(f.x),F-1),min(int(f.y),F-1),min(int(f.z),F-1));
        e = __ldg(&lut.lmask[(e & 0x7fffffffu) + k.x + ((k.y + (k.z << lut.lmLog2F)) << lut.lmLog2F)]);
        f = (f - vec3f(k)) * fF;
      }
      return e;
    }

    inline __rtc_device
    float BlockStructuredCuBQLSampler::DD::sample(vec3f P, bool dbg) const
    {
      if (lut.table) {
        const int B = 1 << lut.log2B, M = B - 1;
        const vec3f logicalP = (P - gridOrigin) / gridSpacing;
        float sum = 0.f, wsum = 0.f;
        // a brick containing P (hint level first, then the other
        // containing levels) -> the exact levels of P's sub-cell in it
        uint32_t cand = (1u << lut.numLevels) - 1u;
        int hL = -1; vec3i hB; uint32_t hOfs = ~0u, hBlk = 0;
        if (hL < 0) {
          const uint32_t e = lut.lmask ? levelMask(logicalP) : cand;
          cand = e & 0xffffu;
          if (lut.sub) {
            uint32_t probe = lut.numLevels <= 10 ? ((e >> 21) & 0x3ffu) : cand;
            int L = (e & (1u << 20)) ? int((e >> 16) & 15u) : __ffs(probe) - 1;
            while (probe) {
              probe &= ~(1u << L);
              const vec3f q = logicalP * float(1 << L);
              const vec3i c(int(floorf(q.x)),int(floorf(q.y)),int(floorf(q.z)));
              const vec3i b(c.x >> lut.log2B, c.y >> lut.log2B, c.z >> lut.log2B);
              uint32_t blk;
              if ((c.x | c.y | c.z) >= 0 && ((b.x | b.y | b.z) >> 20) == 0
                  && (hOfs = lookup(L,b,blk)) != ~0u) {
                const int sh = lut.log2B - 2;
                cand = __ldg(&lut.sub[blk*64u + ((c.x & M) >> sh) + 4*((c.y & M) >> sh)
                                      + 16*((c.z & M) >> sh)]);
                hL = L; hB = b; hBlk = blk;
                break;
              }
              BN_AMR_STAT(12,1);
              L = __ffs(probe) - 1;
            }
          }
        }
        for (; cand; cand &= cand - 1u) {
          const int L = __ffs(cand) - 1;
          const vec3f g = logicalP * float(1 << L) - vec3f(.5f);
          const vec3f fl(floorf(g.x),floorf(g.y),floorf(g.z));
          const vec3i lo(fl);
          const vec3f fr = g - fl;
          bool any = false;
          BN_AMR_STAT(4,1);
          // common case: all 8 cells in one brick -> one lookup, fixed offsets
          if ((lo.x | lo.y | lo.z) >= 0
              && ((lo.x ^ (lo.x+1)) >> lut.log2B) == 0
              && ((lo.y ^ (lo.y+1)) >> lut.log2B) == 0
              && ((lo.z ^ (lo.z+1)) >> lut.log2B) == 0) {
            const vec3i brick(lo.x >> lut.log2B, lo.y >> lut.log2B, lo.z >> lut.log2B);
            BN_AMR_STAT(5,1);
            if (((brick.x | brick.y | brick.z) >> 20) == 0) {
              uint32_t blk;
              const uint32_t ofs = (L == hL && brick == hB) ? hOfs : lookup(L,brick,blk);
              if (ofs != ~0u) {
                const float *v = scalars + ofs
                  + (lo.x & M) + B * ((lo.y & M) + B * (lo.z & M));
                const int sy = B, sz = B * B;
                const float v000 = __ldg(v),         v100 = __ldg(v+1);
                const float v010 = __ldg(v+sy),      v110 = __ldg(v+sy+1);
                const float v001 = __ldg(v+sz),      v101 = __ldg(v+sz+1);
                const float v011 = __ldg(v+sz+sy),   v111 = __ldg(v+sz+sy+1);
                const float x0 = 1.f - fr.x, y0 = 1.f - fr.y, z0 = 1.f - fr.z;
                const float w000 = z0*y0*x0, w100 = z0*y0*fr.x, w010 = z0*fr.y*x0, w110 = z0*fr.y*fr.x;
                const float w001 = fr.z*y0*x0, w101 = fr.z*y0*fr.x, w011 = fr.z*fr.y*x0, w111 = fr.z*fr.y*fr.x;
                sum += w000*v000 + w100*v100 + w010*v010 + w110*v110
                     + w001*v001 + w101*v101 + w011*v011 + w111*v111;
                wsum += 1.f;
                any = true;
              }
            }
            if (any) BN_AMR_STAT(2,1);
            if (!any && lut.nested) break;
            continue;
          }
          // straddling stencil: lo's brick and its neighbour table
          if (lut.nbr && (lo.x | lo.y | lo.z) >= 0) {
            const vec3i b0(lo.x >> lut.log2B, lo.y >> lut.log2B, lo.z >> lut.log2B);
            uint32_t blk = ~0u, ofs0 = ~0u;
            if (((b0.x | b0.y | b0.z) >> 20) == 0) {
              if (L == hL && b0 == hB) { ofs0 = hOfs; blk = hBlk; }
              else ofs0 = lookup(L,b0,blk);
            }
            if (ofs0 != ~0u) {
              BN_AMR_STAT(6,1);
              const uint4 n0 = __ldg(lut.nbr + 2*blk), n1 = __ldg(lut.nbr + 2*blk + 1);
              const int sx = (lo.x & M) == M, sy = (lo.y & M) == M, sz = (lo.z & M) == M;
#pragma unroll
              for (int c = 0; c < 8; c++) {
                const int cx = c & 1, cy = (c >> 1) & 1, cz = c >> 2;
                const int k = (cx & sx) | ((cy & sy) << 1) | ((cz & sz) << 2);
                const uint32_t o
                  = (k & 4)
                  ? ((k & 2) ? ((k & 1) ? n1.w : n1.z) : ((k & 1) ? n1.y : n1.x))
                  : ((k & 2) ? ((k & 1) ? n0.w : n0.z) : ((k & 1) ? n0.y : n0.x));
                if (o == ~0u) continue;
                const float v = __ldg(scalars + o + ((lo.x + cx) & M)
                                      + B * (((lo.y + cy) & M) + B * ((lo.z + cz) & M)));
                const float w = (cx ? fr.x : 1.f - fr.x) * (cy ? fr.y : 1.f - fr.y)
                              * (cz ? fr.z : 1.f - fr.z);
                sum += w * v; wsum += w; any = true;
              }
              if (any) BN_AMR_STAT(2,1);
              continue;
            }
          }
          // general case: the 2x2x2 cells straddle brick boundaries; visit
          // each distinct brick once (per axis: lo's brick, hi's brick).
          // (A table of the distinct bricks indexed by per-axis bits was
          // slower: dynamically indexed, it lands in local memory under
          // the 32-register cap.)
          const vec3i hi(lo.x + 1, lo.y + 1, lo.z + 1);
          BN_AMR_STAT(6,1);
          const vec3i b0(lo.x >> lut.log2B, lo.y >> lut.log2B, lo.z >> lut.log2B);
          const vec3i b1(hi.x >> lut.log2B, hi.y >> lut.log2B, hi.z >> lut.log2B);
          for (int bz = b0.z; bz <= b1.z; bz++)
            for (int by = b0.y; by <= b1.y; by++)
              for (int bx = b0.x; bx <= b1.x; bx++) {
                if ((bx | by | bz) < 0 || ((bx | by | bz) >> 20) != 0) continue;
                uint32_t blk;
                const uint32_t ofs = lookup(L,vec3i(bx,by,bz),blk);
                if (ofs == ~0u) continue;
                const float *base = scalars + ofs;
#pragma unroll
                for (int c = 0; c < 8; c++) {
                  const vec3i cell(lo.x + (c & 1), lo.y + ((c >> 1) & 1), lo.z + (c >> 2));
                  if ((cell.x >> lut.log2B) != bx || (cell.y >> lut.log2B) != by
                      || (cell.z >> lut.log2B) != bz) continue;
                  const float v = __ldg(base + (cell.x & M) + B * ((cell.y & M) + B * (cell.z & M)));
                  const float w = ((c & 1) ? fr.x : 1.f - fr.x)
                    * (((c >> 1) & 1) ? fr.y : 1.f - fr.y)
                    * ((c >> 2) ? fr.z : 1.f - fr.z);
                  sum += w * v; wsum += w; any = true;
                }
              }
          if (any) BN_AMR_STAT(2,1);
          if (!any && lut.nested) break;
        }
        return wsum == 0.f ? NAN : sum / wsum;
      }
      BlockStructuredSamplerPTD ptd(this);

      auto lambda = [&](const uint32_t primID) -> int {
        ptd.visitBrick(P,primID);
        return CUBQL_CONTINUE_TRAVERSAL;
      };
      cuBQL::box3f box; box.lower = box.upper = (const cuBQL::vec3f &)P;
      cuBQL::fixedBoxQuery::forEachPrim(lambda,bvh,box);
      return ptd.sumWeights == 0.f ? NAN : (ptd.sumWeightedValues  / ptd.sumWeights);
    }
#endif
  }
}


