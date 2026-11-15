// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/render/OptixGlobals.h"
#include "native/Context.h"
#include "native/GlobalModel.h"
#include "native/ModelSlot.h"
#include "native/render/SamplerRegistry.h"
#include "native/render/MaterialRegistry.h"
#include "native/render/SplitTraceDispatch.h"

RTC_DECLARE_GLOBALS(BARNEY_NS::native::OptixGlobals);

namespace BARNEY_NS {
  namespace native {

    struct TraceRays {
      /*! host: trace kernels for this launch (see RTC_CUDA_TRACE_LAUNCH) */
      static int splitTraceMode(const void *h_lpData)
      { return ((const OptixGlobals *)h_lpData)->splitTrace; }
#if RTC_DEVICE_CODE
      inline __rtc_device static 
      void run(rtc::TraceInterface &ti);

      /*! packet kernels (split mode 6): the ray of queue slot 'rayID',
          set up exactly as run() sets it up; false if out of range
          (accel is always set) */
      inline __rtc_device static
      bool getRay(rtc::TraceInterface &ti, int rayID,
                  rtc::AccelHandle &accel, vec3f &org, vec3f &dir,
                  float &t0, float &t1, bool &terminateOnHit,
                  int &recordIdx)
      {
        auto &lp = OptixGlobals::get(ti);
        accel = lp.accel;
        if (rayID >= lp.numRays) return false;
        recordIdx = rayID;
        const Ray &ray = lp.rays[rayID];
        dir = ray.dir;
        if (dir.x == 0.f) dir.x = 1e-6f;
        if (dir.y == 0.f) dir.y = 1e-6f;
        if (dir.z == 0.f) dir.z = 1e-6f;
        org = ray.org;
        t0 = 0.f;
        t1 = ray.tMax;
        terminateOnHit = lp.shadowAnyHit && ray.isShadowRay;
        return true;
      }
#endif
    };

#if RTC_DEVICE_CODE
    inline __rtc_device  
    void TraceRays::run(rtc::TraceInterface &ti)
    {
      const int rayID
        = ti.getLaunchIndex().x
        + ti.getLaunchDims().x
        * ti.getLaunchIndex().y;

      auto &lp = OptixGlobals::get(ti);

      if (rayID >= lp.numRays)
        return;
      
      Ray &ray = lp.rays[rayID];
      
      vec3f dir = ray.dir;
      if (dir.x == 0.f) dir.x = 1e-6f;
      if (dir.y == 0.f) dir.y = 1e-6f;
      if (dir.z == 0.f) dir.z = 1e-6f;
#if BARNEY_RTC_CUDA
      // shadow rays only ask "anything in the way?": in opaque worlds the
      // first hit answers that (Bounce.h only tests !hadHit())
      ti.terminateOnHit = lp.shadowAnyHit && ray.isShadowRay;
      ti.template traceRayT<SplitTraceDispatch>(lp.accel,
#else
      ti.traceRay(lp.accel,
#endif
                  ray.org,
                  dir,
                  0.f,
                  ray.tMax,
                  /* PRD */
                  (void *)&ray);
    }
#endif
  
    RTC_EXPORT_TRACE2D(traceRays,native::TraceRays);
  }
}

