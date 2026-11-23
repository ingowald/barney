// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/Group.h"
#include "native/material/HostMaterial.h"
#include "native/render/World.h"
#include <set>

namespace BARNEY_NS {
  namespace native {
    
    struct GlobalModel;
    struct Context;
    struct Texture;
    struct Light;

    struct LDGContext;

    /* iw - TODO merge this with LDGContext - 'old' native barney had
       the concept of having multiple models, but anari doesn't have
       that (it's closest equivalent is multiple 'frame' objects), so
       this does't make any sense to keep around any more */
    struct ModelSlot : public SlottedObject {
      typedef std::shared_ptr<ModelSlot> SP;

      ModelSlot(GlobalModel *model,
                LDGContext *ldgContext);
      virtual ~ModelSlot();

      /*! pretty-printer for printf-debugging */
      std::string toString() const override { return "barney::ModelSlot"; }
    
      void setInstances(Group **groups,
                        const affine3f *xfms,
                        int numInstances);
      void updateInstanceTransforms(const affine3f *xfms, int numInstances);
      void setInstanceAttributes(const std::string &which, const PODData::SP &data);
      void setInstanceMotionDeltas(const affine3f *deltas, int numInstances);
      void updateWorldLightsFromInstances();
      void flattenInstancesForDevice(Device *device,
                                     std::vector<rtc::Group *> *rtcGroups,
                                     std::vector<affine3f> &rtcTransforms,
                                     std::vector<int> *inputInstIDs);

      struct {
        std::vector<Group::SP> groups;
        std::vector<affine3f>  xfms;
        std::vector<int>       userIDs;
      } instances;

      /*! split trace kernels this world can use: 0 = none (legacy), 1 =
          split with user geometry, 3 = split, triangles only, 4 = split
          with an inline per-candidate filter (cut plane and/or
          non-opaque triangle materials), 5 = like 4 with macro-cell
          volumes. Requires split-capable geometry and volume types, and
          opaque materials on user geometry (their coverage logic is not
          split yet). */
      int splitTraceMode(bool cutPlaneActive) const;
      /*! every volume is block-structured AMR and there is no user
          geometry (triangles allowed): the inline AMR kernel (mode 16) */
      bool amrVolumesOnly() const;
      /*! some triangle mesh has a non-opaque material: the filtering
          kernels (modes 4/5) then run stochastic coverage, whose RNG
          advances with traversal order, so shadow rays must not stop at
          their first accepted hit */
      bool needsCoverageFilter() const;
      /*! every geometry is a triangle mesh, no volumes */
      bool trianglesOnly() const;
      /*! no volumes, and every geometry has an AnariMatte material:
          every hit's BSDF is Lambertian (shading kernel specialization) */
      bool allMatte() const;
      /*! triangles only, every material an AnariMatte with a constant
          color, no normal attributes: every hit takes the lean resolve
          (ResolveLean.h), which the shading kernel can then do itself */
      bool leanResolveOnly() const;
      /*! w9d: number of distinct non-triangle geometry types (user
          geometry kinds) in the model. Cached: computed on first use
          after setInstances()/build() (the host asks once per trace
          launch; it only picks m15's block size, so a stale value after
          a group-only change costs speed, never correctness) */
      int numUserGeomTypes() const;
      mutable int cachedNumUserGeomTypes = -1;

      rtc::AccelHandle getInstanceAccel(Device *device)
      {
        auto *pld = getPLD(device);
        if (!pld || !pld->instanceGroup)
          return 0;
        return rtc::getAccelHandle(pld->instanceGroup);
      }
#if BARNEY_RTC_CUDA
      /*! every BLAS of this slot's world has a 4-wide BVH */
      bool allBlasWide(Device *device)
      {
        auto *pld = getPLD(device);
        return pld && pld->instanceGroup && rtc::allBlasWide(pld->instanceGroup);
      }
      /*! this slot's world has triangles, all in 4-wide BLASes */
      bool triangleBlasWide(Device *device)
      {
        auto *pld = getPLD(device);
        return pld && pld->instanceGroup && rtc::triangleBlasWide(pld->instanceGroup);
      }
#endif
    
      struct PLD {
        rtc::Group *instanceGroup = 0;
      };
      PLD *getPLD(Device *device);
      std::vector<PLD> perLogical;

      void build();

      // ------------------------------------------------------------------
      // do not change order of these:
      // ------------------------------------------------------------------
      GlobalModel   *const model;
      LDGContext    *const ldgContext;
      World::SP    world;

    };

  }
}
