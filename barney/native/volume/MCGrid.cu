// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/volume/MCGrid.h"
#include "native/volume/Volume.h"

namespace BARNEY_NS {
  namespace native {
    
    MajorantsGrid::MajorantsGrid(MCGrid::SP mcGrid)
      : mcGrid(mcGrid),
        devices(mcGrid->devices)
    {
      perLogical.resize(devices->numLogical);
    }

    MajorantsGrid::~MajorantsGrid()
    {
      for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        if (pld->majorantsBuffer) {
          device->rtc->freeBuffer(pld->majorantsBuffer);
          pld->majorantsBuffer = 0;
        }
      }
    }
  
    MCGrid::MCGrid(const DevGroup::SP &devices)
      : devices(devices)
    {
      perLogical.resize(devices->numLogical);
      for (auto device : *devices) {
        PLD *pld = getPLD(device);
        auto rtc = device->rtc;
        SetActiveGPU forDuration(device);

        pld->scalarRangesBuffer = rtc->createBuffer(sizeof(range1f));
      }
    }

    MCGrid::~MCGrid()
    {
      for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        if (pld->scalarRangesBuffer) {
          device->rtc->freeBuffer(pld->scalarRangesBuffer);
          pld->scalarRangesBuffer = 0;
        }
      }
    }

    /* kernel CODE */
    __rtc_global
    void clearMCs(const rtc::ComputeInterface &ci, MCGrid::DD grid)
    {
#if RTC_DEVICE_CODE
      int ix = ci.getThreadIdx().x
        +ci.getBlockIdx().x*ci.getBlockDim().x;
      if (ix >= grid.dims.x*grid.dims.y*grid.dims.z) return;
    
      grid.scalarRanges[ix] = { +BARNEY_INF, -BARNEY_INF };
#endif
    }
  
    /*! re-set all cells' ranges to "infinite empty" */
    void MCGrid::clearCells()
    {
      size_t numCells = owl::common::reduce_mul(dims);
      const int bs = 1024;
      // cuda num blocks
      // const int nb = (int)divRoundUp((size_t)numCells,(size_t)bs);
      const int nb = (int)dru(numCells,bs);
    
      for (auto device : *devices) {
        auto d_grid = getDD(device);
        __rtc_launch(device->rtc,
                     clearMCs,
                     nb,bs,
                     d_grid);
      }
      for (auto device : *devices) 
        device->sync();
    }
  
    
    __rtc_global
    void mapMCs(const rtc::ComputeInterface &ci,
                MajorantsGrid::DD grid,
                TransferFunction::DD xf)
    {
#if RTC_DEVICE_CODE
      int ix = ci.getThreadIdx().x
        +ci.getBlockIdx().x*ci.getBlockDim().x;
      if (ix >= grid.dims.x*grid.dims.y*grid.dims.z) return;
      range1f scalarRange = grid.scalarRanges[ix];
      grid.majorants[ix] = xf.majorant(scalarRange);
#endif
    }
  
    /*! index range of the cells with a non-zero majorant (float atomics:
        exact for cell indices below 2^24) */
    __rtc_global
    void activeMCs(const rtc::ComputeInterface &ci,
                   MajorantsGrid::DD grid,
                   float *range)
    {
#if RTC_DEVICE_CODE
      int ix = ci.getThreadIdx().x
        +ci.getBlockIdx().x*ci.getBlockDim().x;
      if (ix >= grid.dims.x*grid.dims.y*grid.dims.z) return;
      if (!(grid.majorants[ix] > 0.f)) return;
      const int x = ix % grid.dims.x;
      const int y = (ix / grid.dims.x) % grid.dims.y;
      const int z = ix / (grid.dims.x*grid.dims.y);
      rtc::fatomicMin(&range[0],(float)x);
      rtc::fatomicMin(&range[1],(float)y);
      rtc::fatomicMin(&range[2],(float)z);
      rtc::fatomicMax(&range[3],(float)x);
      rtc::fatomicMax(&range[4],(float)y);
      rtc::fatomicMax(&range[5],(float)z);
#endif
    }

    void MajorantsGrid::computeMajorants(Volume *volume)
    {
      if (dims != mcGrid->dims)
        resize(mcGrid->dims); 
      assert(volume);
      auto dims = mcGrid->dims;
      assert(dims.x > 0);
      assert(dims.y > 0);
      assert(dims.z > 0);
      size_t numCells = owl::common::reduce_mul(dims);
      const int bs = 1024;
      const int nb = (int)dru(numCells,bs);
      for (auto device : *devices) 
        device->sync();
    
      for (auto device : *devices) {
        auto d_xf = volume->xf.getDD(device);
        auto dd = getDD(device);
        __rtc_launch(device->rtc,
                     mapMCs,
                     nb,bs,
                     dd,d_xf);
      }
      for (auto device : *devices) 
        device->sync();
      // active cell range (same on all devices: computed on the first)
      {
        auto device = (*devices)[0];
        SetActiveGPU forDuration(device);
        auto rtc = device->rtc;
        float h[6] = { 1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f };
        float *d = (float *)rtc->allocMem(sizeof(h));
        rtc->copy(d,h,sizeof(h));
        __rtc_launch(rtc,activeMCs,nb,bs,getDD(device),d);
        rtc->sync();
        rtc->copy(h,d,sizeof(h));
        rtc->sync();
        rtc->freeMem(d);
        const char *e = getenv("BARNEY_MC_ACTIVE");   // 0: whole grid (A/B)
        if (e && atoi(e) == 0) { activeLo = vec3i(0); activeHi = dims - vec3i(1); }
        else if (h[3] < h[0]) { activeLo = vec3i(0); activeHi = vec3i(-1); }
        else {
          activeLo = vec3i((int)h[0],(int)h[1],(int)h[2]);
          activeHi = vec3i((int)h[3],(int)h[4],(int)h[5]);
        }
      }
    }
  
    /*! allocate memory for the given grid */
    void MajorantsGrid::resize(vec3i dims)
    {
      assert(dims.x > 0);
      assert(dims.y > 0);
      assert(dims.z > 0);
      if (dims == this->dims)
        return;
      mcGrid->resize(dims);
      size_t numCells = owl::common::reduce_mul(dims);
    
      for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        auto rtc = device->rtc;
        auto *replacement = rtc->createBuffer(sizeof(float)*numCells);
        if (pld->majorantsBuffer)
          rtc->freeBuffer(pld->majorantsBuffer);
        pld->majorantsBuffer = replacement;
      }
      for (auto device : *devices)
        device->sync();
      // A failed partial multi-device resize must remain retryable.
      this->dims = dims;
    }

    /*! allocate memory for the given grid */
    void MCGrid::resize(vec3i dims)
    {
      assert(dims.x > 0);
      assert(dims.y > 0);
      assert(dims.z > 0);
      if (dims == this->dims)
        return;
      this->dims = dims;
      size_t numCells = owl::common::reduce_mul(dims);
      for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        auto rtc = device->rtc;
        auto *replacement = rtc->createBuffer(sizeof(range1f)*numCells);
        rtc->freeBuffer(pld->scalarRangesBuffer);
        pld->scalarRangesBuffer = replacement;
      }
      for (auto device : *devices) 
        device->sync();
    }
  
    /*! get cuda-usable device-data for given device ID (relative to
      devices in the devgroup that this gris is in */
    MCGrid::DD MCGrid::getDD(Device *device) 
    {
      PLD *pld = getPLD(device);
    
      MCGrid::DD dd;
    
      dd.scalarRanges
        = (range1f*)pld->scalarRangesBuffer->getDD();

      dd.dims = dims;
      dd.gridOrigin = gridOrigin;
      dd.gridSpacing = gridSpacing;
      return dd;
    }

    /*! get cuda-usable device-data for given device ID (relative to
      devices in the devgroup that this gris is in */
    MajorantsGrid::DD MajorantsGrid::getDD(Device *device) 
    {
      MajorantsGrid::DD dd;

      (MCGrid::DD&)dd = mcGrid->getDD(device);
    
      PLD *pld = getPLD(device);
      dd.majorants
        = (float *)pld->majorantsBuffer->getDD();
      dd.activeLo = activeLo;
      dd.activeHi = activeHi;
      return dd;
    }

  }
} // ::barney



