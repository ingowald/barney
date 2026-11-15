// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/geometry/Spheres.h"
#include "native/render/Ray.h"
#include "native/render/SplitTraceKinds.h"

namespace BARNEY_NS {
  namespace native {

#if RTC_DEVICE_CODE
    /*! Geometry-only ray/sphere test for the current primitive, with the
        "move the origin" trick (Ray Tracing Gems 2). On a hit closer than
        the current tMax this stores the object-space hit position in
        ray.P (read back when the hit is shaded), writes the world-space
        distance to 'out_hit_t' and returns true. Shared by the legacy
        intersect program and the split trace kernel so both produce
        bit-identical hits. */
    BARNEY_PROGRAM_INLINE __rtc_device
    bool spheresIntersectGeometry(rtc::TraceInterface &ti, float &out_hit_t)
    {
      const int primID = ti.getPrimitiveIndex();
      const auto &self = *(const Spheres::DD*)ti.getProgramData();
      auto &ray = *(Ray*)ti.getPRD();

      vec3f center = self.origins[primID];
      float radius = self.radii?self.radii[primID]:self.defaultRadius;

      const vec3f old_org  = ti.getObjectRayOrigin();
      const vec3f dir  = ti.getObjectRayDirection();
      vec3f org = old_org;
      float t_move = max(0.f,length(center - old_org)-3.f*radius);
      org = org + t_move * dir;
      float t_max = ti.getRayTmax() - t_move;
      if (t_max < 0.f) return false;

      float hit_t = t_max;

      float tmin = max(0.f,ti.getRayTmin()-t_move);
      const vec3f oc = org - center;
      const float a = dot(dir,dir);
      const float b = dot(oc, dir);
      const float c = dot(oc, oc) - radius * radius;
      const float discriminant = b * b - a * c;

      if (discriminant < 0.f) return false;

      {
        float temp = (-b - sqrtf(discriminant)) / a;
        if (temp < hit_t && temp > tmin)
          hit_t = temp;
      }

      {
        float temp = (-b + sqrtf(discriminant)) / a;
        if (temp < hit_t && temp > tmin)
          hit_t = temp;
      }

      if (hit_t >= t_max) return false;

      // "abuse" ray.P to store local sphere coordinate
      vec3f osPositionOfHit = /*shifted!*/org + /*shifted!*/hit_t*dir;
      ray.P = osPositionOfHit;

      out_hit_t = hit_t + t_move;
      return true;
    }

    /*! split trace kernel entry: geometry only, no shading, no calls */
    struct SpheresSplitIntersect {
      static inline __rtc_device void intersect(rtc::TraceInterface &ti)
      {
        float hit_t;
        if (spheresIntersectGeometry(ti,hit_t))
          ti.reportIntersection(hit_t,0);
      }
    };
#endif

  }
}
