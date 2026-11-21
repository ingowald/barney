// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0/

#include "rtcore/cuda/Device.h"
#include "rtcore/cuda/Group.h"
#include "rtcore/cuda/Geom.h"
#include "rtcore/cuda/GeomType.h"
#include "rtcore/cuda/Buffer.h"

namespace BARNEY_NS {
  namespace rtc {
    
    int physicalDeviceCount() 
    {
      int count = 0;
      BARNEY_CUDA_CALL(GetDeviceCount(&count));
      return count;
    }
      
    bool allBlasWide(Group *ig)
    {
      auto *instances = dynamic_cast<InstanceGroup *>(ig);
      return instances && instances->allWide;
    }

    bool triangleBlasWide(Group *ig)
    {
      auto *instances = dynamic_cast<InstanceGroup *>(ig);
      return instances && instances->triWide;
    }

    rtc::AccelHandle getAccelHandle(Group *ig)
    { return ig->getDD(); }
    
    Device::~Device()
    {
      SetActiveGPU forDuration(this);
      for (int i=0;i<NUM_TRACE_SCRATCH;i++)
        if (traceScratch[i])
          BARNEY_CUDA_CALL_NOTHROW(Free(traceScratch[i]));
    }

    void *Device::getTraceScratch(size_t numBytes, int slot)
    {
      if (numBytes > traceScratchBytes[slot]) {
        SetActiveGPU forDuration(this);
        // pending kernels on our stream may still use the old buffer
        BARNEY_CUDA_CALL(StreamSynchronize(stream));
        if (traceScratch[slot]) BARNEY_CUDA_CALL(Free(traceScratch[slot]));
        BARNEY_CUDA_CALL(Malloc(&traceScratch[slot], numBytes));
        traceScratchBytes[slot] = numBytes;
      }
      return traceScratch[slot];
    }
    
    std::string Device::toString() const
    { return "rtc::cuda::Device(physical="+std::to_string(physicalID)+")"; }
    
    void Device::freeGroup(Group *g)
    { delete g; }

    Denoiser *Device::createDenoiser()
    { return nullptr; }

    Buffer *Device::createBuffer(size_t numBytes,
                                 const void *initValues)
    {
      return new Buffer(this,numBytes,initValues);
    }

    void Device::freeBuffer(Buffer *b)
    {
      delete b;
    }

    void Device::freeGeomType(GeomType *gt)
    {
      delete gt;
    }

    void Device::freeGeom(Geom *g)
    {
      delete g;
    }
      
    Group *
    Device::createTrianglesGroup(const std::vector<Geom *> &geoms)
    {
      return new TrianglesGeomGroup(this,geoms);
    }
      
    Group *
    Device::createUserGeomsGroup(const std::vector<Geom *> &geoms)
    {
      return new UserGeomGroup(this,geoms);
    }
    
    Group *
    Device::createInstanceGroup(const std::vector<Group *> &groups,
                                const std::vector<int>      &instIDs,
                                const std::vector<affine3f> &xfms)
    {
      return new InstanceGroup(this,groups,instIDs,xfms);
    }

    void Device::buildPipeline()
    {
    }
    
    void Device::buildSBT()
    {
    }

  }    
}
