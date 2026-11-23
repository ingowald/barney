// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define BARNEY_MATERIAL_INLINE __forceinline__
#ifndef BARNEY_VEC_RAY_READ
# define BARNEY_VEC_RAY_READ 1
#endif
/* m8: occluded shadow rays skip the resolve (only hadHit() is used) */
#ifndef BARNEY_M8_SHADOW_BYPASS
# define BARNEY_M8_SHADOW_BYPASS 1
#endif
/* m8: lean resolve for constant matte materials without normal attributes */
#ifndef BARNEY_M8_LEAN
# define BARNEY_M8_LEAN 1
#endif
#include "native/render/OptixGlobals.h"
#include "native/Context.h"
#include "native/GlobalModel.h"
#include "native/ModelSlot.h"
#include "native/render/SamplerRegistry.h"
#include "native/render/MaterialRegistry.h"
#include "native/render/SplitTraceDispatch.h"
#include "native/render/ResolveLean.h"

RTC_DECLARE_GLOBALS(BARNEY_NS::native::OptixGlobals);
#if BARNEY_RTC_CUDA
static_assert(sizeof(BARNEY_NS::native::LeanHitRecord)
              == sizeof(BARNEY_NS::rtc::TraceInterface::HitRecord)
              && offsetof(BARNEY_NS::native::LeanHitRecord,primID)
              == offsetof(BARNEY_NS::rtc::TraceInterface::HitRecord,primID)
              && offsetof(BARNEY_NS::native::LeanHitRecord,tMax)
              == offsetof(BARNEY_NS::rtc::TraceInterface::HitRecord,tMax),
              "LeanHitRecord must mirror TraceInterface::HitRecord");
#endif

namespace BARNEY_NS {
  namespace native {

    struct TraceRays {
      /*! host: trace kernels for this launch (see RTC_CUDA_TRACE_LAUNCH) */
      static int splitTraceMode(const void *h_lpData)
      { return ((const OptixGlobals *)h_lpData)->splitTrace; }
      /*! host: skip the resolve kernel (m8); shade resolves */
      static bool deferResolve(const void *h_lpData)
      { return ((const OptixGlobals *)h_lpData)->deferResolve != 0; }
      /*! host (w9d): block size of the m15 launch, 0 = default */
      static int resolveUserBlock(const void *h_lpData)
      { return ((const OptixGlobals *)h_lpData)->resolveUserBlock; }
      /*! host: ray generation of this launch (BARNEY_W3B_LPT) */
      static int traceGeneration(const void *h_lpData)
      { return ((const OptixGlobals *)h_lpData)->generation; }
      /*! host (p7a): the launch's world (accel handle), for the per-world
          refill choice (rtc::tri::w9bWorld) */
      static const void *traceAccel(const void *h_lpData)
      { return (const void *)((const OptixGlobals *)h_lpData)->accel; }
#if RTC_DEVICE_CODE
      /*! w11b SPEC: this launch's ray count (launch params on the device) */
      __forceinline__ __rtc_device static
      int numRaysOf(const rtc::TraceInterface &ti)
      { return OptixGlobals::get(ti).numRays; }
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
        Ray *ray = lp.rays + rayID;
        __builtin_assume(__isGlobal(ray));
#if BARNEY_M8_SHADOW_BYPASS || BARNEY_M8_LEAN
        /* the ray's flag bits (Ray.h: bsdfType:4, isInMedium,
           isShadowRay, crosshair, _dbg in the uint16 at byte 64) */
        uint16_t *flagPtr = (uint16_t *)((uint8_t *)ray + 64);
        const uint16_t flags = *flagPtr;
        const bool isShadow = (flags >> 5) & 1;
#endif
#if BARNEY_M8_SHADOW_BYPASS
        /* occluded shadow ray: shade only tests hadHit() (Bounce.h), so
           mark the hit (any BSDF type != NONE) and record tHit (the
           multi-GPU hit reduction compares it); no resolve */
        if (isShadow && !lp.hitIDs) {
          *flagPtr = (uint16_t)((flags & ~0xfu) | PackedBSDF::TYPE_Lambertian);
          ray->tMax = h.tMax;
          return;
        }
#endif
        const auto *model = (const rtc::InstanceGroup::DeviceRecord *)lp.accel;
        const rtc::InstanceGroup::InstanceRecord &inst
          = model->instanceRecords[h.instID];
        const auto *header = (const rtc::Geom::SBTHeader *)
          (inst.group.sbt + h.geomID * inst.group.sbtEntrySize);
        const Triangles::DD &self = *(const Triangles::DD *)(header+1);
#if BARNEY_M8_LEAN
        {
          /* lean path (ResolveLean.h): no HitAttributes / PackedBSDF in
             local memory; the hit tail is stored from registers */
          const World::DD &world = lp.world;
          const DeviceMaterial &material = world.materials[self.materialID];
          if (leanMatteQualifies(material,self)) {
            const int primID = h.primID, instID = h.instID;
            const float depth = h.tMax;
            if (lp.hitIDs) {
              if (depth < lp.hitIDs[rayID].depth) {
                lp.hitIDs[rayID].primID = primID;
                lp.hitIDs[rayID].instID
                  = world.instIDToUserInstID
                  ? world.instIDToUserInstID[instID]
                  : instID;
                lp.hitIDs[rayID].objID  = self.userID;
                lp.hitIDs[rayID].depth  = depth;
              }
            }
            const LeanHit hit
              = leanMatteResolve(inst,self,material,primID,
                                 h.triangleBarycentrics.x,
                                 h.triangleBarycentrics.y);
            Ray r;
            memcpy((uint8_t *)&r + 64,&flags,2);
            leanSetHit(r,hit,depth);
            uint4 tail[7];
            memcpy(tail,(uint8_t *)&r + 32,112);
            uint8_t *base = (uint8_t *)ray;
            *(uint2 *)__builtin_assume_aligned(base + 40,8)
              = make_uint2(tail[0].z,tail[0].w);
#pragma unroll
            for (int i = 1; i < 7; i++)
              ((uint4 *)__builtin_assume_aligned(base + 32,16))[i] = tail[i];
            ray->tMax = depth;
            return;
          }
        }
#endif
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

      /*! w9b: prefetch the record of queue slot 'rayID' (the refill
          kernel's next rays); l2: to L2 only */
      __forceinline__ __rtc_device static
      void prefetchRay(rtc::TraceInterface &ti, int rayID, bool l2)
      {
        auto &lp = OptixGlobals::get(ti);
        if (rayID >= lp.numRays) return;
#if BARNEY_RTC_CUDA && BARNEY_RAY_SPLIT
        const void *p = lp.raySplit ? (const void *)rayHotPtr(lp.rays,rayID)
                                    : (const void *)(lp.rays + rayID);
#else
        const void *p = (const void *)(lp.rays + rayID);
#endif
        if (l2) asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
        else    asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
      }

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
#if BARNEY_RTC_CUDA && BARNEY_RAY_SPLIT
        if (lp.raySplit) {
          // hot record [0,32): org, dir, tMax, flags (one sector)
          const uint4 *rq = rayHotPtr(lp.rays,rayID);
#if BARNEY_RAY_V8 && BARNEY_RAY_SPLIT >= 2
          uint4 q0, q1;
          ld256(rq,q0,q1);
#else
          const uint4 q0 = rq[0], q1 = rq[1];
#endif
          org = vec3f(__uint_as_float(q0.x),__uint_as_float(q0.y),__uint_as_float(q0.z));
          dir = vec3f(__uint_as_float(q0.w),__uint_as_float(q1.x),__uint_as_float(q1.y));
          t1  = __uint_as_float(q1.z);
          if (dir.x == 0.f) dir.x = 1e-6f;
          if (dir.y == 0.f) dir.y = 1e-6f;
          if (dir.z == 0.f) dir.z = 1e-6f;
          t0 = 0.f;
          terminateOnHit = lp.shadowAnyHit && rayFlagsShadow(q1.w);
          return true;
        }
#endif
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
#if BARNEY_RAY_SPLIT && !BARNEY_VEC_RAY_READ
# error "BARNEY_RAY_SPLIT needs BARNEY_VEC_RAY_READ (flags from the hot record)"
#endif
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
      
#if BARNEY_RTC_CUDA && BARNEY_RAY_SPLIT
      // split layout (Ray.h): 64-B hot records; [0,32) = org, dir, tMax,
      // flags. The PRD points at the hot record (the split kernels record
      // hits in the trace scratch, never through the PRD).
      Ray &ray = lp.raySplit
        ? *(Ray *)rayHotPtr(lp.rays,rayID) : lp.rays[rayID];
#else
      Ray &ray = lp.rays[rayID];
#endif
#if BARNEY_RTC_CUDA && BARNEY_VEC_RAY_READ
      // org, dir, tMax = the ray's first 28 bytes: two 16-byte loads
      // instead of seven strided 4-byte ones (rays are 144 B apart)
      static_assert(offsetof(Ray,org) == 0 && offsetof(Ray,dir) == 12
                    && offsetof(Ray,tMax) == 24, "Ray layout");
      const uint4 *rq = (const uint4 *)__builtin_assume_aligned(&ray,16);
#if BARNEY_RAY_V8 && BARNEY_RAY_SPLIT >= 2
      uint4 q0, q1;
      if (lp.raySplit) ld256(rq,q0,q1);
      else { q0 = rq[0]; q1 = rq[1]; }
#else
      const uint4 q0 = rq[0], q1 = rq[1];
#endif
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
#if BARNEY_RAY_SPLIT && BARNEY_VEC_RAY_READ
      ti.terminateOnHit = lp.shadowAnyHit
        && (lp.raySplit ? rayFlagsShadow(q1.w) : ray.isShadowRay);
#else
      ti.terminateOnHit = lp.shadowAnyHit && ray.isShadowRay;
#endif
      float t0 = 0.f, t1 = rTMax;
      // m3/m7 never clip: take the kernel's literal mode so t0 folds to 0
      const int m = (ti.traceMode == 3 || ti.traceMode == 7
                     || ti.traceMode == 19)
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
      /* p6: the PRD. Of the split kernels only m13 dereferences it: its
         triangle coverage filter (TrianglesPrograms::anyHitImpl<FILTER>)
         reads and advances ray.rngSeed (Ray bytes [32,40)) and reads the
         flag bits (isShadowRay, Ray byte 64). In a split frame the
         queue entry is only the hot record (org, dir, tMax, flags in
         [28,30)), so those bytes belong to the NEXT queue entry: the
         coin flips were keyed on the neighbour's origin and the filter
         overwrote it. m13 therefore gets a proxy Ray holding the hot
         fields, the flags at their Ray offset and the rngSeed from its
         real storage (split layout 2: PathState::splitRng; layout 1: hot
         bytes [32,40)); the advanced seed is written back there, so the
         fused shade consumes the same RNG state as in a non-split frame
         (where the filter advances the queue Ray's rngSeed in place).
         Modes 3/6/7/9/19 (w5b any-hit) never touch the PRD (NoFilter
         traversal). The volume kernels (5, AMR 16/18) read the ray's
         rngSeed through it, but never run in split frames: those need
         the fused resolve (deferResolve: modes 3/6/7/9/13 only). */
      void *prd = (void *)&ray;
#if BARNEY_RAY_SPLIT && BARNEY_VEC_RAY_READ
      /* (in non-split frames too: a PRD that is always local memory
         keeps the filter's per-candidate seed updates in L1, as the
         global queue Ray could not) */
      Ray proxy;
      /* the mode as a local before the call: traceRayT gets ti by
         reference, so a member read after it is not constant-folded
         (and would put this code into every other split kernel) */
      const bool m13 = ti.traceMode == 13;
      if (m13) {
        uint4 *pp = (uint4 *)__builtin_assume_aligned(&proxy,16);
        pp[0] = q0; pp[1] = q1;
        uint16_t f16;
        uint64_t rng0;
        if (lp.raySplit) {
          f16 = (uint16_t)q1.w;
# if BARNEY_RAY_SPLIT >= 2
          rng0 = lp.states[rayID].splitRng;
# else
          rng0 = *(const uint64_t *)((const uint8_t *)&ray + 32);
# endif
        } else {
          f16 = *(const uint16_t *)((const uint8_t *)&ray + RAY_FLAGS_OFS);
          rng0 = *(const uint64_t *)((const uint8_t *)&ray + 32);
        }
        memcpy((uint8_t *)&proxy + RAY_FLAGS_OFS,&f16,2);
        memcpy(&proxy.rngSeed,&rng0,sizeof(rng0));
        prd = (void *)&proxy;
      }
#endif
      ti.template traceRayT<Dispatch>(lp.accel,
                  rOrg,
                  dir,
                  t0,
                  t1,
                  /* PRD */
                  prd,
                  lp.cutPlane);
#if BARNEY_RAY_SPLIT && BARNEY_VEC_RAY_READ
      if (m13) {
        /* write the (possibly advanced) seed back. Nothing of the ray is
           kept live across the traversal (m13 runs at 32-thread blocks:
           4 more registers cost it one warp per SM): lp, the slot and the
           layout are re-read, the store is unconditional */
        static_assert(sizeof(proxy.rngSeed) == sizeof(uint64_t),
                      "rngSeed is the 8-byte splitRng");
        uint64_t rng1;
        memcpy(&rng1,&proxy.rngSeed,sizeof(rng1));
        const OptixGlobals &lp2 = OptixGlobals::get(ti);
        const int rid
          = ti.getLaunchIndex().x
          + ti.getLaunchDims().x
          * ti.getLaunchIndex().y;
        uint64_t *slot = (uint64_t *)((uint8_t *)(lp2.rays + rid) + 32);
        if (lp2.raySplit)
# if BARNEY_RAY_SPLIT >= 2
          slot = &lp2.states[rid].splitRng;
# else
          slot = (uint64_t *)((uint8_t *)rayHotPtr(lp2.rays,rid) + 32);
# endif
        *slot = rng1;
      }
#endif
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

