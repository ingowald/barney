// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/Device.h"
#include "rtcore/vulkan/Geom.h"

struct _VKNAccel;

namespace BARNEY_NS {
  namespace rtc {

    struct RecycledGeomAccel;
    struct RecycledInstanceAccel;

    struct Group {
      Group(Device *device) : device(device) {}
      virtual ~Group() = default;

      virtual rtc::AccelHandle getDD() const { return 0; }
      virtual void buildAccel() = 0;
      void refitAccel() { buildAccel(); }
      virtual void setTransforms(const std::vector<affine3f> &xfms)
      { assert(0); }

      Device *const device;
    };

    /*! bottom-level accel over either triangles or user geometries.

        Vulkanite cannot free accels or geometries, so once we have
        created one we keep it around, and re-use it for the next group
        that has the same types of geometries. That makes sure apps that
        re-create their groups in every frame do not run out of
        memory. */
    struct GeomGroup : public Group {
      GeomGroup(Device *device,
                GeomType::Kind kind,
                const std::vector<Geom *> &geoms);
      ~GeomGroup() override;

      void buildAccel() override;

      GeomType::Kind      const kind;
      std::vector<Geom *> const geoms;
      /*! null if there are no non-empty geoms in this group */
      RecycledGeomAccel *accel = 0;
    private:
      void releaseAccel();
    };

    /*! what a rtc::AccelHandle points to. MUST match TraversableWorld in
        rtcore/vulkan/slang/trace.slang.h */
    struct TraversableWorld {
      uint64_t traversable;
      /*! the IDs that were passed to createInstanceGroup() */
      uint64_t instIDs;
    };

    struct InstanceGroup : public Group {
      InstanceGroup(Device *device,
                    const std::vector<Group *>  &groups,
                    const std::vector<int>      &instIDs,
                    const std::vector<affine3f> &xfms);
      ~InstanceGroup() override;

      rtc::AccelHandle getDD() const override
      { return (rtc::AccelHandle)d_world; }
      void buildAccel() override;
      void setTransforms(const std::vector<affine3f> &xfms) override;

      std::vector<Group *> const groups;
      std::vector<int>     const instIDs;
      std::vector<affine3f> xfms;
      RecycledInstanceAccel *accel = 0;
      /*! device copy of a TraversableWorld; null if world is empty */
      void *d_world   = 0;
      void *d_instIDs = 0;
    private:
      void releaseAccel();
    };

  }
}
