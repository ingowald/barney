// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/material/DeviceMaterial.h"
#include "native/render/Sampler.h"
#include "native/render/HitAttributes.h"
#include "barney_rtc.h"
#include "native/render/World.h"
#include "native/render/HitIDs.h"

namespace BARNEY_NS {
  namespace native {

    /*! defines all constant global launch parameter data. The struct
      type itself is also defined on the host (so its contents can
      be marshalled there, but the 'get()' method can only be
      available in device programs

      note: the optixgloals *struct* shuld be visible on the host so
      host knows how to marshal data for device; but the
      implementation parts (asking for pointer to globals) should only
      be able in device programs
    */
    struct OptixGlobals {
#if BARNEY_DEVICE_PROGRAM
// #if RTC_DEVICE_CODE
      static inline __rtc_device
      const OptixGlobals &get(const rtc::TraceInterface &dev);

      /*! Returns true if a hit at parameter hit_t is on the invisible
        side of the cutting plane and should be rejected. */
      static inline __rtc_device
      bool hitOnInvisibleSide(const OptixGlobals &globals,
                              float hit_t,
                              const rtc::TraceInterface &ti)
      {
        const vec4f &cp = globals.cutPlane;
        if (cp.w <= -1e28f) return false;
        vec3f hitPos = (vec3f)ti.getWorldRayOrigin()
          + hit_t * (vec3f)ti.getWorldRayDirection();
        return dot(vec3f(cp.x, cp.y, cp.z), hitPos) + cp.w < 0.f;
      }
#endif

      /*! the current ray queue for the traceRays() kernel */
      Ray             *rays;
      /*! info for primid/geomid/instid info; may be null if not required */
      HitIDs          *hitIDs;

      /*! number of ryas in the queue */
      int              numRays;

      /*! this device's world to trace rays into */
      rtc::AccelHandle accel;
      World::DD        world;

      /*! cutting plane (nx,ny,nz,d); disabled when w <= -1e28 */
      vec4f            cutPlane{0.f, 0.f, 0.f, -1e30f};

      /*! host-side decision (cuda backend): 0 = legacy kernel that shades
          inside traversal; 1 = split traverse-only + resolve kernels;
          3 = split, triangles-only traverse kernel. See
          Context::traceRaysLocally and ModelSlot::splitTraceMode */
      int              splitTrace = 0;
      /*! split modes 1/3/6 (opaque, no cut plane, no volumes): shadow
          rays may stop at their first hit */
      int              shadowAnyHit = 0;
      /*! the shading kernel resolves the hits itself (fused lean matte
          resolve, see shadeRays.cu): no m8 launch */
      int              deferResolve = 0;
      /*! BARNEY_RAY_SPLIT: the queue holds 64-B hot records (Ray.h) */
      int              raySplit = 0;
      /*! host: ray generation of this trace launch (w3b m3 order) */
      int              generation = -1;
      /*! w9d, host: block size of the user-geometry resolve kernel (m15);
          0 = BARNEY_RESOLVE_BLOCK. See Context::makeTraceLP */
      int              resolveUserBlock = 0;
      /*! the read queue's path states (p6: in split frames the m13
          coverage filter keeps the ray's rngSeed in PathState::splitRng,
          not in the 32-B hot record the PRD would otherwise point at) */
      PathState       *states = nullptr;
    };

#if BARNEY_DEVICE_PROGRAM
// #if RTC_DEVICE_CODE
    inline __rtc_device
    const OptixGlobals &OptixGlobals::get(const rtc::TraceInterface &ti)
    {
      return *(OptixGlobals*)ti.getLPData();
    }
#endif
    
  }
}
