// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/amr/BlockStructuredCuBQLSampler.h"
#include <functional>
#include <thread>
#include <atomic>
#include <array>
#include <cmath>

namespace BARNEY_NS {
  namespace native {
    
    BlockStructuredCuBQLSampler
    ::BlockStructuredCuBQLSampler(BlockStructuredField *field)
      : field(field),
        devices(field->devices)
    {
      perLogical.resize(devices->numLogical);
    }

    BlockStructuredCuBQLSampler::PLD *
    BlockStructuredCuBQLSampler::getPLD(Device *device) 
    {
      assert(device);
      assert(device->contextRank() >= 0);
      assert(device->contextRank() < perLogical.size());
      return &perLogical[device->contextRank()];
    }
  
    BlockStructuredCuBQLSampler::DD
    BlockStructuredCuBQLSampler::getDD(Device *device)
    {
      DD dd;
      (BlockStructuredField::DD &)dd = field->getDD(device);
      dd.bvh = getPLD(device)->bvh;
      dd.lut = getPLD(device)->lut;
      return dd;
    }

    /*! see Lut in the header; fields that do not qualify keep the BVH */
    void BlockStructuredCuBQLSampler::buildLut(Device *device, PLD *pld)
    {
      if (pld->lut.table) return;
      const char *env = getenv("BARNEY_AMR_LUT");
      if (env && atoi(env) == 0) return;
      const int n = field->numBlocks;
      std::vector<vec3i> org(n), dims(n);
      std::vector<int> lev(n);
      auto rtc = device->rtc;
      rtc->copy(org.data(), field->perBlock.origins->getDD(device), n*sizeof(vec3i));
      rtc->copy(dims.data(),field->perBlock.dims->getDD(device),    n*sizeof(vec3i));
      rtc->copy(lev.data(), field->perBlock.levels->getDD(device),  n*sizeof(int));
      std::vector<uint64_t> ofs(n);
      rtc->copy(ofs.data(), field->perBlock.offsets->getDD(device), n*sizeof(uint64_t));
      rtc->sync();
      // the entry's w holds the block's scalar offset (saves the dependent
      // perBlock.offsets load per level); needs 32-bit offsets
      for (int i = 0; i < n; i++) if (ofs[i] >= 0xffffffffull) return;
      const vec3i B0 = dims[0];
      int log2B = 0;
      while ((1 << log2B) < B0.x) log2B++;
      if (B0.x != B0.y || B0.x != B0.z || (1 << log2B) != B0.x) return;
      int numLevels = 0;
      for (int i = 0; i < n; i++) {
        if (dims[i] != B0 || lev[i] < 0 || lev[i] > 15) return;
        if ((org[i].x | org[i].y | org[i].z) & (B0.x-1)) return;
        if ((org[i].x | org[i].y | org[i].z) < 0) return;
        if (((org[i].x | org[i].y | org[i].z) >> log2B) >> 20) return;
        numLevels = std::max(numLevels, lev[i]+1);
      }

      // BARNEY_AMR_LUT_LOAD=k: at least k slots per brick (shorter probes)
      const char *ldEnv = getenv("BARNEY_AMR_LUT_LOAD");
      const uint32_t slotsPer = ldEnv ? std::max(2,atoi(ldEnv)) : 8;
      uint32_t size = 1;
      while (size < slotsPer*(uint32_t)n) size *= 2;
      std::vector<uint4> table(size, make_uint4(0,0xffffffffu,0,0));
      auto find = [&](int L, vec3i b) -> int {
        const uint32_t klo = amrLutKeyLo(b), khi = amrLutKeyHi(L,b);
        uint32_t h = amrLutHash(L,b) & (size-1);
        while (table[h].y != 0xffffffffu) {
          if (table[h].x == klo && table[h].y == khi) return (int)table[h].z;
          h = (h+1) & (size-1);
        }
        return -1;
      };
      for (int i = 0; i < n; i++) {
        const vec3i b(org[i].x >> log2B, org[i].y >> log2B, org[i].z >> log2B);
        if (find(lev[i],b) >= 0) return;  // two blocks on one brick: not a brick layout
        uint32_t h = amrLutHash(lev[i],b) & (size-1);
        while (table[h].y != 0xffffffffu) h = (h+1) & (size-1);
        table[h] = make_uint4(amrLutKeyLo(b),amrLutKeyHi(lev[i],b),(uint32_t)i,(uint32_t)ofs[i]);
      }
      // proper nesting: the parent brick of every fine brick exists
      int nested = 1;
      for (int i = 0; i < n && nested; i++)
        if (lev[i] > 0) {
          const vec3i pc(org[i].x >> 1, org[i].y >> 1, org[i].z >> 1);
          if (find(lev[i]-1, vec3i(pc.x >> log2B, pc.y >> log2B, pc.z >> log2B)) < 0) nested = 0;
        }
      // ---- level mask tree (see Lut::lmask) ----
      const char *lmEnv = getenv("BARNEY_AMR_LMASK");
      // BARNEY_AMR_LMASK=depth (0: off), BARNEY_AMR_LMASK_F=log2 fanout,
      // BARNEY_AMR_LMASK_MB=memory budget (splits stop beyond it)
      const char *fEnv = getenv("BARNEY_AMR_LMASK_F"), *mbEnv = getenv("BARNEY_AMR_LMASK_MB");
      const int lg = fEnv ? atoi(fEnv) : 3, F = 1 << lg, F3 = F*F*F;
      const int maxDepth = lmEnv ? atoi(lmEnv) : 1;
      const size_t budget = (size_t)(mbEnv ? atof(mbEnv) : 256.0) * (1u<<20) / 4;
      std::vector<uint32_t> lm;
      vec3i lmDims(0);
      if (maxDepth > 0) {
        // the stencil of level L uses cell i for level-0 positions in
        // [(i-.5)/2^L,(i+1.5)/2^L): a block's dilated box (+eps for the
        // device's float arithmetic; a superset only costs a miss)
        const double eps = 1e-4;
        std::vector<std::array<double,6>> box(n);
        for (int i = 0; i < n; i++) {
          const double s = 1.0 / (1 << lev[i]);
          for (int a = 0; a < 3; a++) {
            box[i][a]   = (org[i][a] - .5) * s - eps + 1.0;            // top origin -1
            box[i][a+3] = (org[i][a] + dims[i][a] + .5) * s + eps + 1.0;
          }
          for (int a = 0; a < 3; a++)
            lmDims[a] = std::max(lmDims[a], (int)std::ceil(box[i][a+3]));
        }
        const size_t nTop = (size_t)lmDims.x*lmDims.y*lmDims.z;
        if (nTop > (64u<<20)) lmDims = vec3i(0);
        else {
          lm.assign(nTop, 0u);
          // pass d ORs every block's level bit into the depth-d leaves it
          // overlaps; then depth-d leaves with more than one level split
          std::vector<size_t> leaves;                // entries at depth d
          for (size_t i = 0; i < nTop; i++) leaves.push_back(i);
          for (int d = 0; d <= maxDepth; d++) {
            for (int i = 0; i < n; i++) {
              const uint32_t bit = 1u << lev[i];
              const double *b = box[i].data();
              // descend from the top grid
              std::function<void(size_t,double,double,double,double,int)> visit
                = [&](size_t e, double x, double y, double z, double sz, int dep) {
                if (lm[e] & 0x80000000u) {
                  const size_t c0 = lm[e] & 0x7fffffffu; const double cs = sz / F;
                  int lo[3], hi[3]; const double o[3] = {x,y,z};
                  for (int a = 0; a < 3; a++) {
                    lo[a] = std::max(0,(int)std::floor((b[a]-o[a])/cs));
                    hi[a] = std::min(F-1,(int)std::ceil((b[a+3]-o[a])/cs)-1);
                  }
                  for (int kz = lo[2]; kz <= hi[2]; kz++)
                    for (int ky = lo[1]; ky <= hi[1]; ky++)
                      for (int kx = lo[0]; kx <= hi[0]; kx++)
                        visit(c0+kx+F*(ky+F*kz),x+kx*cs,y+ky*cs,z+kz*cs,cs,dep+1);
                } else if (dep == d) lm[e] |= bit;
              };
              for (int tz = std::max(0,(int)std::floor(b[2])); tz < std::min(lmDims.z,(int)std::ceil(b[5])); tz++)
                for (int ty = std::max(0,(int)std::floor(b[1])); ty < std::min(lmDims.y,(int)std::ceil(b[4])); ty++)
                  for (int tx = std::max(0,(int)std::floor(b[0])); tx < std::min(lmDims.x,(int)std::ceil(b[3])); tx++)
                    visit(tx+(size_t)lmDims.x*(ty+(size_t)lmDims.y*tz),tx,ty,tz,1.0,0);
            }
            if (d == maxDepth) break;
            std::vector<size_t> next;
            for (size_t e : leaves)
              if (__builtin_popcount(lm[e]) > 1 && lm.size() + F3 <= budget) {
                const size_t c0 = lm.size();
                lm.resize(c0 + F3, 0u);
                lm[e] = 0x80000000u | (uint32_t)c0;
                for (int k = 0; k < F3; k++) next.push_back(c0 + k);
              }
            leaves.swap(next);
            if (leaves.empty()) break;
          }
          // descend to the leaves overlapping box [b0,b1) (top-grid units)
          auto forLeaves = [&](const double *b0, const double *b1, auto &&fn) {
            std::function<void(size_t,double,double,double,double)> visit
              = [&](size_t e, double x, double y, double z, double sz) {
              if (!(lm[e] & 0x80000000u)) {
                double v = 1.;
                const double o[3] = {x,y,z};
                for (int a = 0; a < 3; a++)
                  v *= std::max(0.,std::min(b1[a],o[a]+sz)-std::max(b0[a],o[a]));
                fn(e,v);
                return;
              }
              const size_t c0 = lm[e] & 0x7fffffffu; const double cs = sz / F;
              int lo[3], hi[3]; const double o[3] = {x,y,z};
              for (int a = 0; a < 3; a++) {
                lo[a] = std::max(0,(int)std::floor((b0[a]-o[a])/cs));
                hi[a] = std::min(F-1,(int)std::ceil((b1[a]-o[a])/cs)-1);
              }
              for (int kz = lo[2]; kz <= hi[2]; kz++)
                for (int ky = lo[1]; ky <= hi[1]; ky++)
                  for (int kx = lo[0]; kx <= hi[0]; kx++)
                    visit(c0+kx+F*(ky+F*kz),x+kx*cs,y+ky*cs,z+kz*cs,cs);
            };
            for (int tz = std::max(0,(int)std::floor(b0[2])); tz < std::min(lmDims.z,(int)std::ceil(b1[2])); tz++)
              for (int ty = std::max(0,(int)std::floor(b0[1])); ty < std::min(lmDims.y,(int)std::ceil(b1[1])); ty++)
                for (int tx = std::max(0,(int)std::floor(b0[0])); tx < std::min(lmDims.x,(int)std::ceil(b1[0])); tx++)
                  visit(tx+(size_t)lmDims.x*(ty+(size_t)lmDims.y*tz),tx,ty,tz,1.0);
          };
          // per brick: 4^3 sub-cells (2^3 cells each) with the exact set of
          // levels whose stencil can reach a point in them (dilated blocks
          // overlapping the sub-cell); found through the hint level's brick
          std::vector<uint16_t> sub((size_t)n*64, 0);
          if (B0.x >= 4) {
           // (read-only queries; bricks in parallel)
           std::atomic<int> nextBrick(0);
           auto worker = [&]() {
            std::vector<std::array<double,6>> near;
            std::vector<int> nearLev;
            for (int i0; (i0 = nextBrick.fetch_add(256)) < n; )
            for (int i = i0; i < std::min(n,i0+256); i++) {
              const double s = 1.0 / (1 << lev[i]);
              double r0[3], r1[3];               // brick region, top-grid units
              for (int a = 0; a < 3; a++) {
                r0[a] = org[i][a] * s + 1.0; r1[a] = (org[i][a] + dims[i][a]) * s + 1.0;
              }
              uint32_t cand = 0;
              forLeaves(r0,r1,[&](size_t e, double) { cand |= lm[e]; });
              uint16_t all = 0;
              near.clear(); nearLev.clear();
              for (int L = 0; L < numLevels; L++) {
                if (!(cand & (1u << L))) continue;
                const double sL = 1.0 / (1 << L), Bd = B0.x;
                int lo[3], hi[3]; double cnt = 1;
                for (int a = 0; a < 3; a++) {
                  lo[a] = std::max(0,(int)std::floor(((r0[a]-1.0)/sL - Bd - .5)/Bd));
                  hi[a] = (int)std::ceil(((r1[a]-1.0)/sL + 0.5)/Bd);
                  cnt *= std::max(0, hi[a]-lo[a]+1);
                }
                if (cnt > 4096) { all |= 1u << L; continue; }
                for (int z = lo[2]; z <= hi[2]; z++)
                  for (int y = lo[1]; y <= hi[1]; y++)
                    for (int x = lo[0]; x <= hi[0]; x++)
                      if (find(L,vec3i(x,y,z)) >= 0) {
                        const int bq[3] = {x,y,z};
                        std::array<double,6> d;
                        for (int a = 0; a < 3; a++) {
                          d[a]   = (bq[a]*Bd - .5) * sL - eps + 1.0;
                          d[a+3] = (bq[a]*Bd + Bd + .5) * sL + eps + 1.0;
                        }
                        near.push_back(d); nearLev.push_back(L);
                      }
              }
              const double cs = (r1[0] - r0[0]) / 4;
              for (int c = 0; c < 64; c++) {
                const double c0[3] = {r0[0] + (c & 3)*cs, r0[1] + ((c >> 2) & 3)*cs, r0[2] + (c >> 4)*cs};
                uint16_t m = all;
                for (size_t k = 0; k < near.size(); k++) {
                  const auto &d = near[k];
                  if (d[0] < c0[0]+cs && d[3] > c0[0] && d[1] < c0[1]+cs && d[4] > c0[1]
                      && d[2] < c0[2]+cs && d[5] > c0[2]) m |= 1u << nearLev[k];
                }
                sub[(size_t)i*64 + c] = m;
              }
            }
           };
           std::vector<std::thread> pool;
           const int nt = std::max(1u,std::min(64u,std::thread::hardware_concurrency()));
           for (int t = 0; t < nt; t++) pool.emplace_back(worker);
           for (auto &t : pool) t.join();
            uint16_t *ds = (uint16_t *)rtc->allocMem(sub.size()*sizeof(uint16_t));
            rtc->copy(ds, sub.data(), sub.size()*sizeof(uint16_t));
            pld->lut.sub = ds;
          }
          // per leaf: hint = the level with the most block volume in it,
          // probed first (bits 16..19, valid bit 20)
          if (lm.size() * numLevels < (size_t(64) << 20)) {
            std::vector<float> vol(lm.size() * numLevels, 0.f);
            for (int i = 0; i < n; i++) {
              const double s = 1.0 / (1 << lev[i]);
              double b0[3], b1[3];
              for (int a = 0; a < 3; a++) {
                b0[a] = org[i][a] * s + 1.0 - eps; b1[a] = (org[i][a] + dims[i][a]) * s + 1.0 + eps;
              }
              forLeaves(b0,b1,[&](size_t e, double v) { vol[e*numLevels+lev[i]] += (float)v; });
            }
            for (size_t e = 0; e < lm.size(); e++) {
              if ((lm[e] & 0x80000000u) || !lm[e]) continue;
              int best = -1; float bv = 0.f;
              for (int L = 0; L < numLevels; L++)
                if (vol[e*numLevels+L] > bv && (lm[e] & (1u << L))) { bv = vol[e*numLevels+L]; best = L; }
              if (best >= 0) lm[e] |= (uint32_t(best) << 16) | (1u << 20);
              // levels whose blocks (not dilated) overlap the leaf: the
              // only ones that can contain a point of it (bits 21..30)
              if (numLevels <= 10)
                for (int L = 0; L < numLevels; L++)
                  if (vol[e*numLevels+L] > 0.f) lm[e] |= 1u << (21 + L);
            }
          }
          uint32_t *dl = (uint32_t *)rtc->allocMem(lm.size()*sizeof(uint32_t));
          rtc->copy(dl, lm.data(), lm.size()*sizeof(uint32_t));
          pld->lut.lmask = dl; pld->lut.lmDims = lmDims; pld->lut.lmLog2F = lg;
          // mean levels per (volume-weighted) point, for the log
          std::function<double(size_t,int)> avg = [&](size_t e, int) -> double {
            if (!(lm[e] & 0x80000000u)) return __builtin_popcount(lm[e] & 0xffffu);
            double s = 0; const size_t c0 = lm[e] & 0x7fffffffu;
            for (int k = 0; k < F3; k++) s += avg(c0+k,0);
            return s / F3;
          };
          double s = 0; size_t nz = 0;
          for (size_t i = 0; i < nTop; i++) if (lm[i]) { s += avg(i,0); nz++; }
          std::cout << "#bn.bsfield: level mask tree: top " << lmDims.x << "x" << lmDims.y
                    << "x" << lmDims.z << ", " << (lm.size()-nTop)/F3 << " child grids of " << F << "^3 ("
                    << lm.size()*4/1e6 << " MB), mean levels/point " << (nz ? s/nz : 0.)
                    << std::endl;
        }
      }
      // neighbour offsets per block (see Lut::nbr); BARNEY_AMR_NBR=0: off
      {
        const char *nbEnv = getenv("BARNEY_AMR_NBR");
        if (!(nbEnv && atoi(nbEnv) == 0)) {
          std::vector<uint32_t> nb((size_t)n*8);
          for (int i = 0; i < n; i++) {
            const vec3i b(org[i].x >> log2B, org[i].y >> log2B, org[i].z >> log2B);
            nb[(size_t)i*8] = (uint32_t)ofs[i];
            for (int k = 1; k < 8; k++) {
              const int j = find(lev[i],vec3i(b.x+(k&1),b.y+((k>>1)&1),b.z+(k>>2)));
              nb[(size_t)i*8+k] = j >= 0 ? (uint32_t)ofs[j] : ~0u;
            }
          }
          uint32_t *dn = (uint32_t *)rtc->allocMem(nb.size()*sizeof(uint32_t));
          rtc->copy(dn, nb.data(), nb.size()*sizeof(uint32_t));
          pld->lut.nbr = (const uint4 *)dn;
        }
      }
      uint4 *d = (uint4 *)rtc->allocMem(size*sizeof(uint4));
      rtc->copy(d, table.data(), size*sizeof(uint4));
      rtc->sync();
      pld->lut.table = d; pld->lut.mask = size-1; pld->lut.log2B = log2B;
      pld->lut.numLevels = numLevels; pld->lut.nested = nested;
      std::cout << "#bn.bsfield: block lookup table: " << n << " bricks of " << B0.x
                << "^3, " << numLevels << " levels, " << size << " slots, nested="
                << nested << std::endl;
    }

    void BlockStructuredCuBQLSampler::build()
    {
      int numPrims = field->numBlocks;
      for (auto device : *devices) {
        PLD *pld = getPLD(device);
        { SetActiveGPU forDuration(device); buildLut(device,pld); }
        bvh_t &bvh = pld->bvh;
        if (bvh.nodes != nullptr) {
          /* BVH already built! */
          continue;
        }

        std::cout << "------------------------------------------" << std::endl;
        std::cout << "building BlockStructuredCuBQL BVH!" << std::endl;
        std::cout << "------------------------------------------" << std::endl;

        SetActiveGPU forDuration(device);

        box3f *primBounds
          = (box3f*)device->rtc->allocMem(numPrims*sizeof(box3f));
        range1f *valueRanges
          = (range1f*)device->rtc->allocMem(numPrims*sizeof(range1f));
        field->computeElementBBs(device,primBounds,valueRanges);
        device->rtc->sync();
#if BARNEY_RTC_CPU || defined(__HIPCC__)
        cuBQL::cpu::spatialMedian(bvh,
                                  (const cuBQL::box_t<float,3>*)primBounds,
                                  numPrims,
                                  cuBQL::BuildConfig());
#else
        /*! make sure to have cubql use regular device memory, not async
          mallocs; else we may allocate all memory on the first gpu */
        cuBQL::DeviceMemoryResource memResource;
        cuBQL::gpuBuilder(bvh,
                          (const cuBQL::box_t<float,3>*)primBounds,
                          numPrims,
                          cuBQL::BuildConfig(),
                          0,
                          memResource);
#endif
        device->rtc->sync();
        device->rtc->freeMem(primBounds);
        device->rtc->freeMem(valueRanges);
    
        std::cout << OWL_TERMINAL_LIGHT_GREEN
                  << "#bn.bsfield: cubql bvh built ..."
                  << OWL_TERMINAL_DEFAULT << std::endl;
      }
    }

  }
}
  
