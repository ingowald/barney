// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/sycl/Group.h"

namespace BARNEY_NS {
  namespace rtc {

    rtc::AccelHandle getAccelHandle(Group *g)
    {
      InstanceGroup *ig = dynamic_cast<InstanceGroup *>(g);
      if (!ig)
        throw std::runtime_error("rtc/sycl: can only trace into instance groups");
      return ig->getDD();
    }

    Group::~Group()
    {
      if (embreeScene)
        rtcReleaseScene(embreeScene);
    }

    // ------------------------------------------------------------------
    // geom groups
    // ------------------------------------------------------------------

    GeomGroup::GeomGroup(Device *device,
                         const std::vector<Geom *> &geoms)
      : Group(device),
        geoms(geoms)
    {
      updateRecords();
    }

    GeomGroup::~GeomGroup()
    {
      device->freeMem(d_records);
    }

    void GeomGroup::updateRecords()
    {
      if (!d_records && !geoms.empty())
        d_records = (GeomRecord**)device->allocMem(geoms.size()*sizeof(GeomRecord*));
      std::vector<GeomRecord *> records;
      for (auto geom : geoms)
        records.push_back(geom ? geom->record : nullptr);
      device->copy(d_records,records.data(),records.size()*sizeof(GeomRecord*));
    }

    /*! host-side bounds callback for embree's bvh builder - the
        actual bounds got computed on the device before the build */
    static void userGeomBoundsFunc(const struct RTCBoundsFunctionArguments* args)
    {
      const UserGeom *geom = (const UserGeom *)args->geometryUserPtr;
      const box3f bounds = geom->primBounds[args->primID];
      RTCBounds* bounds_o = args->bounds_o;
      bounds_o->lower_x = bounds.lower.x;
      bounds_o->lower_y = bounds.lower.y;
      bounds_o->lower_z = bounds.lower.z;
      bounds_o->upper_x = bounds.upper.x;
      bounds_o->upper_y = bounds.upper.y;
      bounds_o->upper_z = bounds.upper.z;
    }

    void UserGeomGroup::buildAccel()
    {
      if (embreeScene) {
        rtcReleaseScene(embreeScene);
        embreeScene = 0;
      }
      updateRecords();

      embreeScene = rtcNewScene(device->embreeDevice);
      for (int geomID=0;geomID<(int)geoms.size();geomID++) {
        UserGeom *user = (UserGeom *)geoms[geomID];
        user->computeBounds();
        RTCGeometry eg
          = rtcNewGeometry(device->embreeDevice,RTC_GEOMETRY_TYPE_USER);
        rtcSetGeometryUserPrimitiveCount(eg,user->primCount);
        rtcSetGeometryUserData(eg,user);
        rtcSetGeometryBoundsFunction(eg,userGeomBoundsFunc,user);
        rtcCommitGeometry(eg);
        rtcAttachGeometryByID(embreeScene,eg,geomID);
        rtcReleaseGeometry(eg);
      }
      rtcCommitScene(embreeScene);
    }

    void TrianglesGroup::buildAccel()
    {
      if (embreeScene) {
        rtcReleaseScene(embreeScene);
        embreeScene = 0;
      }
      updateRecords();

      embreeScene = rtcNewScene(device->embreeDevice);
      for (int geomID=0;geomID<(int)geoms.size();geomID++) {
        TrianglesGeom *triangles = (TrianglesGeom *)geoms[geomID];
        RTCGeometry eg
          = rtcNewGeometry(device->embreeDevice,RTC_GEOMETRY_TYPE_TRIANGLE);
        rtcSetSharedGeometryBuffer(eg,RTC_BUFFER_TYPE_INDEX,0,
                                   RTC_FORMAT_UINT3,
                                   triangles->indices,0,
                                   sizeof(vec3i),triangles->numIndices);
        rtcSetSharedGeometryBuffer(eg,RTC_BUFFER_TYPE_VERTEX,0,
                                   RTC_FORMAT_FLOAT3,
                                   triangles->vertices,0,
                                   sizeof(vec3f),triangles->numVertices);
        rtcSetGeometryEnableFilterFunctionFromArguments(eg,true);
        rtcCommitGeometry(eg);
        rtcAttachGeometryByID(embreeScene,eg,geomID);
        rtcReleaseGeometry(eg);
      }
      rtcCommitScene(embreeScene);
    }

    // ------------------------------------------------------------------
    // instance groups
    // ------------------------------------------------------------------

    InstanceGroup::InstanceGroup(Device *device,
                                 const std::vector<Group *>  &groups,
                                 const std::vector<int>      &instIDs,
                                 const std::vector<affine3f> &xfms)
      : Group(device),
        groups(groups),
        xfms(xfms),
        instIDs(instIDs)
    {
      d_dd = (InstanceGroupDD*)device->allocMem(sizeof(InstanceGroupDD));
      device->memsetAsync(d_dd,0,sizeof(InstanceGroupDD));
      device->sync();
    }

    InstanceGroup::~InstanceGroup()
    {
      device->freeMem(d_xfms);
      device->freeMem(d_inverseXfms);
      device->freeMem(d_instIDs);
      device->freeMem((void*)d_groupRecords);
      device->freeMem(d_dd);
    }

    void InstanceGroup::setTransforms(const std::vector<affine3f> &newXfms)
    {
      xfms = newXfms;
    }

    void InstanceGroup::buildAccel()
    {
      if (embreeScene) {
        rtcReleaseScene(embreeScene);
        embreeScene = 0;
      }
      const int numInstances = (int)groups.size();
      if (xfms.size() != groups.size()) {
        xfms.resize(groups.size());
        for (auto &xfm : xfms) xfm = affine3f();
      }
      std::vector<affine3f> inverseXfms = xfms;
      for (auto &xfm : inverseXfms) xfm = rcp(xfm);

      std::vector<int> ids = instIDs;
      if (ids.size() != groups.size()) {
        ids.resize(groups.size());
        for (int i=0;i<numInstances;i++) ids[i] = i;
      }

      std::vector<GeomRecord *const *> groupRecords;
      for (auto group : groups) {
        GeomGroup *gg = dynamic_cast<GeomGroup *>(group);
        if (!gg)
          throw std::runtime_error("rtc/sycl: instances must refer to geom groups");
        groupRecords.push_back(gg->d_records);
      }

      // free the previous device copies only after all pending work
      // (which may still be using them) is done
      device->sync();
      device->freeMem(d_xfms);
      device->freeMem(d_inverseXfms);
      device->freeMem(d_instIDs);
      device->freeMem((void*)d_groupRecords);
      d_xfms = d_inverseXfms = 0;
      d_instIDs = 0;
      d_groupRecords = 0;
      if (numInstances > 0) {
        d_xfms = (affine3f*)device->allocMem(numInstances*sizeof(affine3f));
        d_inverseXfms = (affine3f*)device->allocMem(numInstances*sizeof(affine3f));
        d_instIDs = (int*)device->allocMem(numInstances*sizeof(int));
        d_groupRecords = (GeomRecord *const **)
          device->allocMem(numInstances*sizeof(GeomRecord *const *));
        device->copy(d_xfms,xfms.data(),numInstances*sizeof(affine3f));
        device->copy(d_inverseXfms,inverseXfms.data(),numInstances*sizeof(affine3f));
        device->copy(d_instIDs,ids.data(),numInstances*sizeof(int));
        device->copy((void*)d_groupRecords,groupRecords.data(),
                     numInstances*sizeof(GeomRecord *const *));
      }

      embreeScene = rtcNewScene(device->embreeDevice);
      for (int instIdx=0;instIdx<numInstances;instIdx++) {
        Group *group = groups[instIdx];
        assert(group);
        assert(group->embreeScene);
        RTCGeometry eg
          = rtcNewGeometry(device->embreeDevice,RTC_GEOMETRY_TYPE_INSTANCE);
        rtcSetGeometryInstancedScene(eg,group->embreeScene);
        rtcSetGeometryTransform(eg,0,RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR,
                                &xfms[instIdx]);
        rtcCommitGeometry(eg);
        rtcAttachGeometryByID(embreeScene,eg,instIdx);
        rtcReleaseGeometry(eg);
      }
      rtcCommitScene(embreeScene);

      InstanceGroupDD dd;
      dd.traversable  = rtcGetSceneTraversable(embreeScene);
      dd.xfms         = d_xfms;
      dd.inverseXfms  = d_inverseXfms;
      dd.instIDs      = d_instIDs;
      dd.groupRecords = d_groupRecords;
      dd.numInstances = numInstances;
      device->copy(d_dd,&dd,sizeof(dd));
    }

  }
}
