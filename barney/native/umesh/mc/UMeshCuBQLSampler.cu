// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/umesh/mc/UMeshCuBQLSampler.h"

namespace BARNEY_NS {
  namespace native {

    UMeshCuBQLSampler::UMeshCuBQLSampler(UMeshField *mesh)
      : mesh(mesh),
        device(mesh->device)
    {
      // perLogical.resize(devices->numLogical);
    }

    // UMeshCuBQLSampler::PLD *UMeshCuBQLSampler::getPLD(Device *device) 
    // {
    //   assert(device);
    //   assert(device->contextRank() >= 0);
    //   assert(device->contextRank() < perLogical.size());
    //   return &perLogical[device->contextRank()];
    // }
  
    UMeshCuBQLSampler::DD UMeshCuBQLSampler::getDD()
    {
      DD dd;
      (UMeshField::DD &)dd = mesh->getDD();
      dd.bvh = bvh;
      return dd;
    }

    void UMeshCuBQLSampler::build()
    {
      int numCells = mesh->numCells;
      if (bvh.nodes != 0) {
        /* BVH already built! */
        return;
      }

      // std::cout << "------------------------------------------" << std::endl;
      // std::cout << "building UMeshCuBQL BVH!" << std::endl;
      // std::cout << "------------------------------------------" << std::endl;
      
      SetActiveGPU forDuration(device);
      
      box3f *primBounds
        = (box3f*)device->rtc->allocMem(numCells*sizeof(box3f));
      range1f *valueRanges
        = (range1f*)device->rtc->allocMem(numCells*sizeof(range1f));
      mesh->computeElementBBs(device,
                              primBounds,valueRanges);
      device->rtc->sync();

#if BARNEY_RTC_CPU || defined(__HIPCC__)
      cuBQL::cpu::spatialMedian(bvh,
                                (const cuBQL::box_t<float,3>*)primBounds,
                                numCells,
                                cuBQL::BuildConfig());
#elif BARNEY_RTC_SYCL
      /* build on the host (primBounds is host-accessible shared
         memory), then move the bvh to device-accessible memory */
      cuBQL::cpu::spatialMedian(bvh,
                                (const cuBQL::box_t<float,3>*)primBounds,
                                numCells,
                                cuBQL::BuildConfig());
      {
        auto *hostNodes = bvh.nodes;
        auto *hostPrimIDs = bvh.primIDs;
        bvh.nodes = (decltype(bvh.nodes))
          device->rtc->allocMem(bvh.numNodes*sizeof(*hostNodes));
        device->rtc->copy(bvh.nodes,hostNodes,
                          bvh.numNodes*sizeof(*hostNodes));
        bvh.primIDs = (decltype(bvh.primIDs))
          device->rtc->allocMem(bvh.numPrims*sizeof(*hostPrimIDs));
        device->rtc->copy(bvh.primIDs,hostPrimIDs,
                          bvh.numPrims*sizeof(*hostPrimIDs));
        delete[] hostNodes;
        delete[] hostPrimIDs;
      }
#else
      /*! iw - make sure to have cubql use regular device memory, not
        async mallocs; else we may allocate all memory on the first
        gpu */
      cuBQL::DeviceMemoryResource memResource;
      cuBQL::gpuBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)primBounds,
                        numCells,
                        cuBQL::BuildConfig(),
                        0,
                        memResource);
#endif
      device->rtc->sync();
      device->rtc->freeMem(primBounds);
      device->rtc->freeMem(valueRanges);
    }

  }
} // ::barney

