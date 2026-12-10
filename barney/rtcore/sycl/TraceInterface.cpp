// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/sycl/TraceInterface.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! intersection filter for TRIANGLES geoms, which lets us hook
        any-hit programs into embree's (hardware) triangle
        intersection. User geoms do not use this; they run their
        any-hit programs directly in their intersect callback. */
    RTC_SYCL_INDIRECTLY_CALLABLE
    void rtc_sycl_intersectionFilter(const RTCFilterFunctionNArguments *args)
    {
      if (args->context == nullptr) return;
      int *valid = args->valid;
      if (valid[0] != -1) return;

      TraceInterface *ti = (TraceInterface *)args->context;
      RTCRay *ray = (RTCRay *)args->ray;
      RTCHit *hit = (RTCHit *)args->hit;

      const GeomRecord *record
        = ti->world->groupRecords[hit->instID[0]][hit->geomID];
      if (!record->ah || record->intersect)
        // no any-hit program, or a user geom (which handles its
        // any-hits itself)
        return;

      RTCRay *savedRay = ti->embreeRay;
      RTCHit *savedHit = ti->embreeHit;
      ti->setCurrentHit(hit->instID[0],hit->geomID,hit->primID);
      ti->triangleBarycentrics = { hit->u, hit->v };
      ti->embreeRay = ray;
      ti->embreeHit = hit;
      ti->ignoreThisHit = false;

      record->ah(ti);

      ti->embreeRay = savedRay;
      ti->embreeHit = savedHit;
      if (ti->ignoreThisHit)
        valid[0] = 0;
    }

    /*! intersect callback for all user geometries */
    RTC_SYCL_INDIRECTLY_CALLABLE
    void rtc_sycl_userGeomIntersect(const RTCIntersectFunctionNArguments *args)
    {
      int *valid = args->valid;
      if (!valid[0]) return;
      valid[0] = 0;

      TraceInterface *ti = (TraceInterface *)args->context;
      RTCRayHit *rayHit = (RTCRayHit *)args->rayhit;
      const int instIdx = args->context->instID[0];

      const GeomRecord *record
        = ti->setCurrentHit(instIdx,args->geomID,args->primID);
      if (!record->intersect)
        return;

      RTCRay *savedRay = ti->embreeRay;
      RTCHit *savedHit = ti->embreeHit;
      ti->embreeRay = &rayHit->ray;
      ti->embreeHit = &rayHit->hit;

      /* set to 'no hit found' - this is NOT the ray.tmax value that
         the isec code will test against */
      ti->isec_t = INFINITY;
      record->intersect(ti);
      if (ti->isec_t < INFINITY) {
        // intersect program reported a hit - let any-hit decide
        float save_t = rayHit->ray.tfar;
        rayHit->ray.tfar = ti->isec_t;
        ti->ignoreThisHit = false;
        if (record->ah)
          record->ah(ti);
        if (!ti->ignoreThisHit) {
          rayHit->hit.primID    = args->primID;
          rayHit->hit.geomID    = args->geomID;
          rayHit->hit.instID[0] = instIdx;
          rayHit->hit.u         = 0.f;
          rayHit->hit.v         = 0.f;
          valid[0] = -1;
        } else {
          rayHit->ray.tfar = save_t;
        }
      }
      ti->embreeRay = savedRay;
      ti->embreeHit = savedHit;
    }

    // ------------------------------------------------------------------
    // trace kernel
    // ------------------------------------------------------------------

    TraceKernel2D::TraceKernel2D(Device *device,
                                 size_t sizeOfLP,
                                 TraceLaunchFct launchFct)
      : device(device),
        launchFct(launchFct),
        sizeOfLP(sizeOfLP)
    {
      d_lpData = device->allocMem(sizeOfLP);
    }

    TraceKernel2D::~TraceKernel2D()
    {
      device->sync();
      device->freeMem(d_lpData);
    }

    void TraceKernel2D::launch(vec2i launchDims,
                               const void *kernelData)
    {
      // copy() waits for completion, so this is ordered after any
      // previous launch that may still have been reading d_lpData
      device->copy(d_lpData,kernelData,sizeOfLP);
      launchFct(device,launchDims,d_lpData);
    }

  }
}
