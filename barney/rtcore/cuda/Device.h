// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/cudaCommon/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    int physicalDeviceCount();
    /*! returns why this backend cannot be used on this machine, or an
        empty string if no such problem is known */
    inline std::string unusableReason() { return ""; }
    
    struct Buffer;
    struct Device;
    struct Geom;
    struct GeomType;
    struct Group;
    struct Denoiser;

    struct TraceKernel2D;

    struct Device : public CudaDeviceBase {
      Device(int physicalGPU)
        : CudaDeviceBase(physicalGPU)
      {}
      virtual ~Device();

      std::string toString() const;
      
      void destroy();

      void freeGeomType(GeomType *);

      void freeGeom(Geom *);
      
      Group *
      createTrianglesGroup(const std::vector<Geom *> &geoms);
      
      Group *
      createUserGeomsGroup(const std::vector<Geom *> &geoms);

      Group *
      createInstanceGroup(const std::vector<Group *> &groups,
                          const std::vector<int>      &instIDs,
                          const std::vector<affine3f> &xfms);

      void freeGroup(Group *);
      void buildPipeline();
      void buildSBT();
      Buffer *createBuffer(size_t numBytes,
                           const void *initValues = 0);
      void freeBuffer(Buffer *);
      Denoiser *createDenoiser();

      /*! device-resident scratch for the split trace path's per-ray hit
          records; grows on demand, never shrinks, freed with the device */
      void *getTraceScratch(size_t numBytes, int slot = 0);
      /*! build tensor-core cluster BLASes for triangle groups (needed by
          split trace mode 6); set by the renderer before any build */
      bool buildClusterBLAS = false;
      /*! gather triangle vertices into BVH prim order (one contiguous
          48-byte record per triangle) so leaf tests skip the prim ->
          SBT -> index -> vertex chain */
      bool buildTriangleSoup = true;
      /*! 4-wide BVH for the triangles-only traverse kernel (needs the soup) */
      bool buildWideBVH = true;
      /*! SAH-optimal collapse of triangle BLASes into the 4-wide BVH
          (else the greedy largest-area collapse) */
      bool wideSAH = true;
      /*! SAH instead of spatial-median builds for triangle BVHs */
      bool triangleSAH = false;
      enum { NUM_TRACE_SCRATCH = 3 };
      void  *traceScratch[NUM_TRACE_SCRATCH]      = {};
      size_t traceScratchBytes[NUM_TRACE_SCRATCH] = {};
    };

    struct Denoiser
    {
      Denoiser(Device* device) : device(device) {}
      ~Denoiser() = default;
      void resize(vec2i dims) { outputDims = dims; }
      void run(float blendFactor) {}
      Device* const device;

      vec4f *in_rgba = 0;
      vec4f *out_rgba = 0;
      vec3f *in_normal = 0;

      bool upscaleMode = false;
      vec2i outputDims = {0,0};
    };

    rtc::AccelHandle getAccelHandle(Group *ig);
    /*! instance group whose BLASes all have 4-wide BVHs (WideBVH.h) */
    bool allBlasWide(Group *ig);
    /*! instance group with triangle BLASes, all of them 4-wide */
    bool triangleBlasWide(Group *ig);
  }
}



