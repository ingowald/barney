// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/sycl/Device.h"
#include "rtcore/sycl/GeomType.h"
#include "rtcore/sycl/Group.h"
#include "rtcore/sycl/ComputeInterface.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! embree callbacks used during traversal; these are passed to
        embree via the RTCIntersectArguments, and dispatch to the
        respective geometry's programs. Defined in TraceInterface.cpp */
    RTC_SYCL_INDIRECTLY_CALLABLE
    void rtc_sycl_intersectionFilter(const RTCFilterFunctionNArguments *args);
    RTC_SYCL_INDIRECTLY_CALLABLE
    void rtc_sycl_userGeomIntersect(const RTCIntersectFunctionNArguments *args);

    struct TraceInterface {
      inline void ignoreIntersection()
      { ignoreThisHit = true; }

      inline void reportIntersection(float t, int i)
      { isec_t = t; }

      inline void *getPRD() const
      { return prd; }

      inline const void *getProgramData() const
      { return geomData; }

      inline const void *getLPData() const
      { return lpData; }

      inline vec3i getLaunchDims() const
      { return launchDimensions; }

      inline vec3i getLaunchIndex() const
      { return launchIndex; }

      inline vec2f getTriangleBarycentrics() const
      { return triangleBarycentrics; }

      inline int getPrimitiveIndex() const
      { return primID; }

      inline int getGeometryIndex() const
      { return geomID; }

      inline int getRTCInstanceIndex() const
      { return instIdx; }

      inline int getInstanceID() const
      { return world->instIDs[instIdx]; }

      inline float getRayTmax() const
      { return embreeRay->tfar; }

      inline float getRayTmin() const
      { return embreeRay->tnear; }

      inline vec3f getObjectRayDirection() const
      { return vec3f(embreeRay->dir_x,embreeRay->dir_y,embreeRay->dir_z); }

      inline vec3f getObjectRayOrigin() const
      { return vec3f(embreeRay->org_x,embreeRay->org_y,embreeRay->org_z); }

      inline vec3f getWorldRayDirection() const
      { return worldDirection; }

      inline vec3f getWorldRayOrigin() const
      { return worldOrigin; }

      inline vec3f transformNormalFromObjectToWorldSpace(vec3f v) const
      { return xfmVector(worldToObjectXfm->l.transposed(),v); }

      inline vec3f transformPointFromObjectToWorldSpace(vec3f v) const
      { return xfmPoint(*objectToWorldXfm,v); }

      inline vec3f transformVectorFromObjectToWorldSpace(vec3f v) const
      { return xfmVector(objectToWorldXfm->l,v); }

      inline vec3f transformNormalFromWorldToObjectSpace(vec3f v) const
      { return xfmVector(objectToWorldXfm->l.transposed(),v); }

      inline vec3f transformPointFromWorldToObjectSpace(vec3f v) const
      { return xfmPoint(*worldToObjectXfm,v); }

      inline vec3f transformVectorFromWorldToObjectSpace(vec3f v) const
      { return xfmVector(worldToObjectXfm->l,v); }

      inline void traceRay(rtc::AccelHandle world,
                           vec3f org,
                           vec3f dir,
                           float t0,
                           float t1,
                           void *prdPtr);

      /*! sets up the per-hit state for the given (instance,geom,prim) */
      inline const GeomRecord *setCurrentHit(int instIdx,
                                             int geomID,
                                             int primID)
      {
        this->instIdx = instIdx;
        this->geomID  = geomID;
        this->primID  = primID;
        this->objectToWorldXfm = &world->xfms[instIdx];
        this->worldToObjectXfm = &world->inverseXfms[instIdx];
        const GeomRecord *record = world->groupRecords[instIdx][geomID];
        this->geomData = record->getProgramData();
        return record;
      }

      /* this HAS to be the first entry, embree's callbacks will cast
         the context pointer they get back to a TraceInterface */
      RTCRayQueryContext embreeRayQueryContext;
      vec3i     launchIndex;
      vec3i     launchDimensions;
      bool      ignoreThisHit;
      float     isec_t;
      vec2f     triangleBarycentrics;
      int       primID;
      int       geomID;
      /*! 'linear' instance index in the list of instances we (as an
          rtcore device) were supplied with - not necessarily the
          same as the instance IDs used by the layers above */
      int       instIdx;
      vec3f     worldOrigin;
      vec3f     worldDirection;
      void           *prd;
      const void     *geomData;
      const void     *lpData;
      const affine3f *objectToWorldXfm;
      const affine3f *worldToObjectXfm;
      RTCRay         *embreeRay;
      RTCHit         *embreeHit;
      const InstanceGroupDD *world;
    };

    inline void TraceInterface::traceRay(rtc::AccelHandle _world,
                                         vec3f org,
                                         vec3f dir,
                                         float tmin,
                                         float tmax,
                                         void *prdPtr)
    {
      const InstanceGroupDD *world = (const InstanceGroupDD *)_world;
      if (!world || world->numInstances == 0)
        return;

      this->world          = world;
      this->worldOrigin    = org;
      this->worldDirection = dir;
      this->prd            = prdPtr;

      RTCRayHit rayHit;
      rayHit.ray.org_x = org.x;
      rayHit.ray.org_y = org.y;
      rayHit.ray.org_z = org.z;
      rayHit.ray.tnear = tmin;
      rayHit.ray.dir_x = dir.x;
      rayHit.ray.dir_y = dir.y;
      rayHit.ray.dir_z = dir.z;
      rayHit.ray.time  = 0.f;
      rayHit.ray.tfar  = tmax;
      rayHit.ray.mask  = -1;
      rayHit.ray.id    = 0;
      rayHit.ray.flags = 0;
      rayHit.hit.Ng_x  = 0.f;
      rayHit.hit.Ng_y  = 0.f;
      rayHit.hit.Ng_z  = 0.f;
      rayHit.hit.u     = 0.f;
      rayHit.hit.v     = 0.f;
      rayHit.hit.primID    = RTC_INVALID_GEOMETRY_ID;
      rayHit.hit.geomID    = RTC_INVALID_GEOMETRY_ID;
      rayHit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

      this->embreeRay = &rayHit.ray;
      this->embreeHit = &rayHit.hit;

      rtcInitRayQueryContext(&embreeRayQueryContext);

      RTCIntersectArguments iargs;
      rtcInitIntersectArguments(&iargs);
      iargs.context   = &embreeRayQueryContext;
      iargs.filter    = rtc_sycl_intersectionFilter;
      iargs.intersect = rtc_sycl_userGeomIntersect;
      iargs.feature_mask
        = (RTCFeatureFlags)(RTC_FEATURE_FLAG_TRIANGLE
                            | RTC_FEATURE_FLAG_INSTANCE
                            | RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS
                            | RTC_FEATURE_FLAG_USER_GEOMETRY_CALLBACK_IN_ARGUMENTS);

      rtcTraversableIntersect1(world->traversable,&rayHit,&iargs);

      if (rayHit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
        return;

      // restore the full ray, the callbacks may have pointed us to
      // temporary (object-space) copies
      this->embreeRay = &rayHit.ray;
      this->embreeHit = &rayHit.hit;
      const GeomRecord *record
        = setCurrentHit(rayHit.hit.instID[0],
                        rayHit.hit.geomID,
                        rayHit.hit.primID);
      if (record->ch) {
        triangleBarycentrics = { rayHit.hit.u, rayHit.hit.v };
        record->ch(this);
      }
    }

  }
}

// ==================================================================
// exporting geometry types and trace kernels
// ==================================================================

/*! generates, for a user geometry type 'name', the indirectly-callable
    device programs, a host function that launches the bounds
    kernel, and the createGeomType_<name>() function that the host
    code imports via RTC_IMPORT_USER_GEOM */
#define RTC_EXPORT_USER_GEOM(name,DD,Programs,has_ah,has_ch)            \
  RTC_SYCL_INDIRECTLY_CALLABLE                                          \
  void rtc_sycl_intersect_##name(BARNEY_NS::rtc::TraceInterface *ti)    \
  { Programs::intersect(*ti); }                                          \
  RTC_SYCL_INDIRECTLY_CALLABLE                                          \
  void rtc_sycl_anyHit_##name(BARNEY_NS::rtc::TraceInterface *ti)       \
  { if constexpr (has_ah) Programs::anyHit(*ti); }                       \
  RTC_SYCL_INDIRECTLY_CALLABLE                                          \
  void rtc_sycl_closestHit_##name(BARNEY_NS::rtc::TraceInterface *ti)   \
  { if constexpr (has_ch) Programs::closestHit(*ti); }                   \
  void rtc_sycl_writeBounds_##name(BARNEY_NS::rtc::Device *device,      \
                                   const void *geom,                    \
                                   ::owl::common::box3f *boundsArray,   \
                                   int numPrims)                        \
  {                                                                     \
    device->queue.parallel_for                                          \
      (sycl::range<1>(numPrims),[=](sycl::id<1> idx) {                  \
        int primID = (int)idx[0];                                       \
        BARNEY_NS::rtc::TraceInterface ti;                              \
        Programs::bounds(ti,geom,boundsArray[primID],primID);           \
      });                                                               \
  }                                                                     \
  BARNEY_NS::rtc::GeomType *                                            \
  createGeomType_##name(BARNEY_NS::rtc::Device *device)                 \
  {                                                                     \
    using namespace BARNEY_NS::rtc;                                     \
    return new UserGeomType                                             \
      (device,                                                          \
       sizeof(DD),                                                      \
       rtc_sycl_writeBounds_##name,                                     \
       getDeviceFunctionPointer<rtc_sycl_intersect_##name>(device->queue), \
       (has_ah)                                                         \
       ? getDeviceFunctionPointer<rtc_sycl_anyHit_##name>(device->queue) \
       : nullptr,                                                       \
       (has_ch)                                                         \
       ? getDeviceFunctionPointer<rtc_sycl_closestHit_##name>(device->queue) \
       : nullptr);                                                      \
  }

#define RTC_EXPORT_TRIANGLES_GEOM(name,DD,Programs,has_ah,has_ch)       \
  RTC_SYCL_INDIRECTLY_CALLABLE                                          \
  void rtc_sycl_anyHit_##name(BARNEY_NS::rtc::TraceInterface *ti)       \
  { if constexpr (has_ah) Programs::anyHit(*ti); }                       \
  RTC_SYCL_INDIRECTLY_CALLABLE                                          \
  void rtc_sycl_closestHit_##name(BARNEY_NS::rtc::TraceInterface *ti)   \
  { if constexpr (has_ch) Programs::closestHit(*ti); }                   \
  BARNEY_NS::rtc::GeomType *                                            \
  createGeomType_##name(BARNEY_NS::rtc::Device *device)                 \
  {                                                                     \
    using namespace BARNEY_NS::rtc;                                     \
    return new TrianglesGeomType                                        \
      (device,                                                          \
       sizeof(DD),                                                      \
       (has_ah)                                                         \
       ? getDeviceFunctionPointer<rtc_sycl_anyHit_##name>(device->queue) \
       : nullptr,                                                       \
       (has_ch)                                                         \
       ? getDeviceFunctionPointer<rtc_sycl_closestHit_##name>(device->queue) \
       : nullptr);                                                      \
  }

/*! generates the host-side function that launches a 2D trace kernel
    running 'Class::run(ti)' for every launch index */
#define RTC_EXPORT_TRACE2D(name,Class)                                  \
  void rtc_sycl_launch_##name(BARNEY_NS::rtc::Device *device,           \
                              ::owl::common::vec2i dims,                \
                              const void *d_lpData)                     \
  {                                                                     \
    if (dims.x <= 0 || dims.y <= 0) return;                             \
    device->queue.parallel_for                                          \
      (sycl::range<2>(dims.y,dims.x),[=](sycl::id<2> idx) {             \
        BARNEY_NS::rtc::TraceInterface ti;                              \
        ti.launchIndex = ::owl::common::vec3i((int)idx[1],(int)idx[0],0); \
        ti.launchDimensions = ::owl::common::vec3i(dims.x,dims.y,1);    \
        ti.lpData = d_lpData;                                           \
        Class::run(ti);                                                 \
      });                                                               \
  }
