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
            [+1] = v1-v0, [+2] = v2-v0 (object space; w8: v0.w = geomID, e1.w = primID, e2.w = 0, see W8Locality.h); null if
            not built */
        const float4 *triV;
        /*! 4-wide BVH over the same leaves (WideNode4, see
            TraceInterface.h); null if not built */
        const void *wide4;
        /*! TMA tensor map (CUtensorMap, device memory) over wide4 as a
            [nodes x 32 uint32] tensor; null unless BARNEY_TRI_ASYNC_TMA */
        const void *wide4Tmap;
#if BARNEY_W4A_QNODE
        /*! w4a: 64-byte quantized copy of wide4 (WideNode4Q2, same
            indices), walked by m3 */
        const void *wide4q;
#endif
        /*! treelet traversal (BARNEY_TRI_TREELET): wide4 is laid out as
            the top region (nodes [0,tlTopCount), subtrees of more than T
            nodes) followed by the bottom subtrees, each contiguous;
            tlSubOf[node] = global subtree id of a bottom-subtree root
            (~0u otherwise). Null/0 unless built. */
        const uint32_t *tlSubOf;
        uint32_t tlTopCount;
        /*! w8 (W8Locality.h): the group has one geometry, so every
            prim's geomID is 0 (fills the struct's tail padding) */
        uint32_t w8OneGeom;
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

    /*! treelet traversal: one entry per bottom subtree of every
        treelet-laid-out BLAS (global subtree ids) */
    struct TreeletSub {
      const void *nodes;     // the BLAS's wide4 array
      uint32_t    start;     // first node of the subtree
      uint32_t    size;      // nodes
    };
    std::vector<TreeletSub> &treeletSubs();   // host registry (Group.cu)
    bool &treeletSubsDirty();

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
      /*! host: at least one triangle instance, and every triangle
          instance's group has a 4-wide BVH (other groups may exist: the
          wide-only kernel skips them) */
      bool            triWide = false;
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
      /*! host (w9b): wide nodes of the last build (instanced worlds keep
          the p4a QMIN rule for the m3q walk) */
      uint32_t numWideBuilt = 0;
      /*! 4-wide BVH (device), collapsed from the binary SAH BLAS */
      void *wide4 = 0;
      void *wide4Tmap = 0;
#if BARNEY_W4A_QNODE
      void *wide4q = 0;
#endif
      uint32_t *tlSubOf = 0;
      uint32_t tlTopCount = 0;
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
