// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define BARNEY_MATERIAL_INLINE __forceinline__
#ifndef BARNEY_VEC_RAY_READ
# define BARNEY_VEC_RAY_READ 1
#endif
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
      __forceinline__ __rtc_device static
      void run(rtc::TraceInterface &ti);
#if BARNEY_RTC_CUDA
      /*! the trace kernels' body with a given user-geometry dispatcher;
          runMode<M> picks it at compile time (mode 16: the AMR one), so
          each kernel sees exactly one traceRayT instantiation -- choosing
          at run time made the inliner see both and stop inlining (m15
          shrank from 89K to 15K instructions, +18% time) */
      template<typename Dispatch>
      __forceinline__ __rtc_device static
      void runWith(rtc::TraceInterface &ti);
      template<int M>
      __forceinline__ __rtc_device static
      void runMode(rtc::TraceInterface &ti)
      {
        if constexpr (M == 16 || M == 17 || M == 18) runWith<SplitTraceDispatchAmr>(ti);
        else runWith<SplitTraceDispatch>(ti);
      }
#endif

      /*! packet kernels (split mode 6): the ray of queue slot 'rayID',
          set up exactly as run() sets it up; false if out of range
          (accel is always set) */
#if BARNEY_RTC_CUDA
      /*! triangles-only resolve kernel (m8) */
      __forceinline__ __rtc_device static
      void resolveTriangles(rtc::TraceInterface &ti)
      {
        const int rayID
          = ti.getLaunchIndex().x + ti.getLaunchDims().x * ti.getLaunchIndex().y;
        const OptixGlobals &lp = OptixGlobals::get(ti);
        if (rayID >= lp.numRays) return;
        const rtc::TraceInterface::HitRecord h = ti.hitRecords[rayID];
        if (h.primID < 0) return;
        const auto *model = (const rtc::InstanceGroup::DeviceRecord *)lp.accel;
        const rtc::InstanceGroup::InstanceRecord &inst
          = model->instanceRecords[h.instID];
        const auto *header = (const rtc::Geom::SBTHeader *)
          (inst.group.sbt + h.geomID * inst.group.sbtEntrySize);
        const Triangles::DD &self = *(const Triangles::DD *)(header+1);
        Ray *ray = lp.rays + rayID;
        __builtin_assume(__isGlobal(ray));
        struct X {
          const rtc::InstanceGroup::InstanceRecord &inst;
          __device__ vec3f point(vec3f v) const
          { return xfmPoint(inst.objectToWorldXfm,v); }
          __device__ vec3f normal(vec3f v) const
          { return xfmVector(inst.worldToObjectXfm.l.transposed(),v); }
          __device__ vec3f vector(vec3f v) const
          { return xfmVector(inst.objectToWorldXfm.l,v); }
        } x{inst};
        TrianglesPrograms::resolveDirect(lp,*ray,self,
                                         h.triangleBarycentrics.x,
                                         h.triangleBarycentrics.y,
                                         h.primID,h.instID,h.tMax,rayID,x);
      }
#endif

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
#if BARNEY_RTC_CUDA && BARNEY_VEC_RAY_READ
        // org, dir, tMax: two 16-byte loads (see run())
        const uint4 *rq = (const uint4 *)__builtin_assume_aligned(&ray,16);
        const uint4 q0 = rq[0], q1 = rq[1];
        org = vec3f(__uint_as_float(q0.x),__uint_as_float(q0.y),__uint_as_float(q0.z));
        dir = vec3f(__uint_as_float(q0.w),__uint_as_float(q1.x),__uint_as_float(q1.y));
        t1  = __uint_as_float(q1.z);
#else
        dir = ray.dir;
        org = ray.org;
        t1 = ray.tMax;
#endif
        if (dir.x == 0.f) dir.x = 1e-6f;
        if (dir.y == 0.f) dir.y = 1e-6f;
        if (dir.z == 0.f) dir.z = 1e-6f;
        t0 = 0.f;
        terminateOnHit = lp.shadowAnyHit && ray.isShadowRay;
        return true;
      }
#endif
    };

#if RTC_DEVICE_CODE
#if BARNEY_RTC_CUDA
    __forceinline__ __rtc_device
    void TraceRays::run(rtc::TraceInterface &ti)
    { runWith<SplitTraceDispatch>(ti); }

    template<typename Dispatch>
    __forceinline__ __rtc_device
    void TraceRays::runWith(rtc::TraceInterface &ti)
#else
    __forceinline__ __rtc_device
    void TraceRays::run(rtc::TraceInterface &ti)
#endif
    {
      const int rayID
        = ti.getLaunchIndex().x
        + ti.getLaunchDims().x
        * ti.getLaunchIndex().y;

      auto &lp = OptixGlobals::get(ti);

      if (rayID >= lp.numRays)
        return;
      
      Ray &ray = lp.rays[rayID];
#if BARNEY_RTC_CUDA && BARNEY_VEC_RAY_READ
      // org, dir, tMax = the ray's first 28 bytes: two 16-byte loads
      // instead of seven strided 4-byte ones (rays are 144 B apart)
      static_assert(offsetof(Ray,org) == 0 && offsetof(Ray,dir) == 12
                    && offsetof(Ray,tMax) == 24, "Ray layout");
      const uint4 *rq = (const uint4 *)__builtin_assume_aligned(&ray,16);
      const uint4 q0 = rq[0], q1 = rq[1];
      const vec3f rOrg(__uint_as_float(q0.x),__uint_as_float(q0.y),__uint_as_float(q0.z));
      vec3f dir(__uint_as_float(q0.w),__uint_as_float(q1.x),__uint_as_float(q1.y));
      const float rTMax = __uint_as_float(q1.z);
#else
      const vec3f rOrg = ray.org;
      vec3f dir = ray.dir;
      const float rTMax = ray.tMax;
#endif
      if (dir.x == 0.f) dir.x = 1e-6f;
      if (dir.y == 0.f) dir.y = 1e-6f;
      if (dir.z == 0.f) dir.z = 1e-6f;
#if BARNEY_RTC_CUDA
      // shadow rays only ask "anything in the way?": in opaque worlds the
      // first hit answers that (Bounce.h only tests !hadHit())
      ti.terminateOnHit = lp.shadowAnyHit && ray.isShadowRay;
      float t0 = 0.f, t1 = rTMax;
      // m3/m7 never clip: take the kernel's literal mode so t0 folds to 0
      const int m = (ti.traceMode == 3 || ti.traceMode == 7)
        ? ti.traceMode : lp.splitTrace;
      if ((m == 4 || m == 9 || m == 12 || m == 13) && lp.cutPlane.w > -1e28f) {
        // clip the ray to the visible half-space (as generateRays does
        // for camera rays): every hit outside it would be rejected, and
        // without the clip traversal cannot cull the cut-away half
        vec3f d = dir; // as traceRayT will see it
        if (fabsf(d.x) < 1e-6f) d.x = 1e-6f;
        if (fabsf(d.y) < 1e-6f) d.y = 1e-6f;
        if (fabsf(d.z) < 1e-6f) d.z = 1e-6f;
        const vec3f n(lp.cutPlane.x,lp.cutPlane.y,lp.cutPlane.z);
        const float side = dot(n,rOrg) + lp.cutPlane.w;
        const float s = dot(n,d);
        if (side < 0.f) {
          // origin on the invisible side: visible only past the plane
          if (s <= 0.f) t1 = 0.f;
          else t0 = fmaxf(t0,-side/s);
        } else if (s < 0.f) {
          t1 = fminf(t1,-side/s);
        }
        if (t1 <= t0) t1 = t0; // empty: a miss
      }
      ti.template traceRayT<Dispatch>(lp.accel,
                  rOrg,
                  dir,
                  t0,
                  t1,
                  /* PRD */
                  (void *)&ray,
                  lp.cutPlane);
#else
      ti.traceRay(lp.accel,
                  ray.org,
                  dir,
                  0.f,
                  ray.tMax,
                  /* PRD */
                  (void *)&ray);
#endif
    }
#endif
  
    RTC_EXPORT_TRACE2D(traceRays,native::TraceRays);
  }
}

