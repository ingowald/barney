// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/cudaCommon/Device.h"
#include <cuBQL/bvh.h>
#include "rtcore/cuda/ClusterBLAS.h"
#include "rtcore/cuda/WideBVH.h"

namespace BARNEY_NS {
  namespace rtc {
    
    using cuBQL::bvh3f;

    struct Device;
    
    struct Group {
      Group(Device *device);
      virtual ~Group();
      virtual void buildAccel() = 0;
      virtual void refitAccel() { buildAccel(); }
      virtual void setTransforms(const std::vector<affine3f> &) {}
      AccelHandle getDD() const { return (AccelHandle)d_accel; }

      Device *const device;
      void *d_accel = 0;
      cuBQL::bvh3f::Node *bvhNodes = 0;
    };

    struct GeomGroup : public Group {
      struct Prim { int geomID; int primID; };

      struct DeviceRecord {
        // 0..8b
        uint8_t *sbt;
        // 8..16b
        cuBQL::bvh3f::Node *bvhNodes;
        // 16..24b
        Prim *prims;
        // 24..28b
        uint32_t sbtEntrySize;
        // 28b..32b
        uint32_t/*bool*/ isTrianglesGroup;
        /*! tensor-core trace (split mode 6); zero unless built */
        ClusterBLAS clusters;
        /*! triangle groups, in BVH prim order: [3*primIdx+0] = v0,
            [+1] = v1-v0, [+2] = v2-v0 (object space, w unused); null if
            not built */
        const float4 *triV;
        /*! 4-wide BVH over the same leaves (WideNode4, see
            TraceInterface.h); null if not built */
        const void *wide4;
      };

      virtual DeviceRecord getRecord() = 0;
      GeomGroup(Device *device,
                const std::vector<Geom *> &geoms);
      ~GeomGroup();
      const std::vector<Geom *> geoms;

      uint8_t *sbt          = 0;
      size_t   sbtEntrySize = 0;
      
      int    numPrims = 0;
      Prim  *prims    = 0;
    };

    struct InstanceGroup : public Group {
      struct InstanceRecord {
        affine3f worldToObjectXfm;
        affine3f objectToWorldXfm;
        GeomGroup::DeviceRecord group;
        uint32_t ID;
      };
      struct DeviceRecord {
        cuBQL::bvh3f bvh;
        InstanceRecord *instanceRecords;
      };

      InstanceGroup(Device *device,
                    const std::vector<Group *>  &groups,
                    const std::vector<int>      &instanceIDs,
                    const std::vector<affine3f> &xfms);
      ~InstanceGroup();
      void buildAccel() override;
      void setTransforms(const std::vector<affine3f> &newXfms) override;

      DeviceRecord   *d_deviceRecord = 0;
      InstanceRecord *d_instanceRecords = 0;
      /*! host: every instance's group is a triangle group with a 4-wide
          BVH, so the wide-only traverse kernel (mode 3) can run it */
      bool            allWide = false;
      bvh3f bvh = { 0,0,0,0 };
      const std::vector<Group *>  groups;
      const std::vector<int>      instanceIDs;
      std::vector<affine3f> xfms;
    };
    
    struct TrianglesGeomGroup : public GeomGroup {
      TrianglesGeomGroup(Device *device, const std::vector<Geom *> &geoms);
      ~TrianglesGeomGroup();
      void buildAccel() override;
      DeviceRecord getRecord() override;

      /*! (re)build the tensor-core cluster BLAS from per-prim bounds in
          'prims' order (before the SIMT BVH reorders prims) */
      void buildClusterBLAS(const box3f *primBounds);
      void freeClusterBLAS();
      ClusterBLAS clusters = {};
      /*! contiguous per-prim vertices for the traversal kernels */
      float4 *triV = 0;
      /*! 4-wide BVH (device), collapsed from the binary SAH BLAS */
      void *wide4 = 0;
    };
    
    struct UserGeomGroup : public GeomGroup {
      UserGeomGroup(Device *device, const std::vector<Geom *> &geoms);
      ~UserGeomGroup();
      void buildAccel() override;
      DeviceRecord getRecord() override;
      /*! 4-wide BVH (device) over the same leaves, collapsed from the
          binary BLAS: walked by the generic split kernels' enterBlas hook */
      void *wide4 = 0;
    };
    
  }
}
