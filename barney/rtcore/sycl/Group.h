// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/sycl/Geom.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! device-side data for an instance group (i.e., a 'world'); this
        is what a rtc::AccelHandle points to. Lives in USM memory. */
    struct InstanceGroupDD {
      RTCTraversable    traversable;
      const affine3f   *xfms;
      const affine3f   *inverseXfms;
      const int        *instIDs;
      /*! for each instance, the list of geom records of the group it
          instantiates, indexed by embree geomID */
      GeomRecord *const *const *groupRecords;
      int               numInstances;
    };

    struct Group {
      Group(Device *device) : device(device) {}
      virtual ~Group();
      void refitAccel() { buildAccel(); }
      virtual void buildAccel() = 0;
      virtual void setTransforms(const std::vector<affine3f> &) {}

      RTCScene embreeScene = 0;
      Device *const device;
    };

    struct GeomGroup : public Group {
      GeomGroup(Device *device,
                const std::vector<Geom *> &geoms);
      virtual ~GeomGroup();

      /*! (re-)writes the device-side list of geom records */
      void updateRecords();

      std::vector<Geom *> geoms;
      /*! USM array of geom records, one per geom */
      GeomRecord **d_records = 0;
    };

    struct TrianglesGroup : public GeomGroup {
      TrianglesGroup(Device *device,
                     const std::vector<Geom *> &geoms)
        : GeomGroup(device,geoms)
      {}
      void buildAccel() override;
    };

    struct UserGeomGroup : public GeomGroup {
      UserGeomGroup(Device *device,
                    const std::vector<Geom *> &geoms)
        : GeomGroup(device,geoms)
      {}
      void buildAccel() override;
    };

    struct InstanceGroup : public Group {
      InstanceGroup(Device *device,
                    const std::vector<Group *>  &groups,
                    const std::vector<int>      &instIDs,
                    const std::vector<affine3f> &xfms);
      virtual ~InstanceGroup();

      rtc::AccelHandle getDD() const
      { return (rtc::AccelHandle)d_dd; }

      void buildAccel() override;
      void setTransforms(const std::vector<affine3f> &newXfms) override;

      std::vector<Group*>   groups;
      std::vector<affine3f> xfms;
      std::vector<int>      instIDs;

      /*! device copies of the above */
      affine3f          *d_xfms         = 0;
      affine3f          *d_inverseXfms  = 0;
      int               *d_instIDs      = 0;
      GeomRecord *const **d_groupRecords = 0;
      InstanceGroupDD   *d_dd           = 0;
    };

    rtc::AccelHandle getAccelHandle(Group *g);

  }
}
