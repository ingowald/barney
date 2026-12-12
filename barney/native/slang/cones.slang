// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/cones.slang Slang version of
    native/geometry/Cones.dev.cu */

#include "native/slang/userGeom.slang.h"

float length2(vec3f v) { return dot(v,v); }

vec2i getIndices(Cones *self, int primID)
{
  return (self->indices != nullptr)
    ? self->indices[primID]
    : (2 * primID + vec2i(0,1));
}

box3f Cones_getBounds(Cones *self, int primID)
{
  const vec2i idx = getIndices(self,primID);
  const vec3f pa  = self->vertices[idx.x];
  const vec3f pb  = self->vertices[idx.y];
  const float ra  = self->radii[idx.x];
  const float rb  = self->radii[idx.y];
  return box3f(min(pa-ra,pb-rb),max(pa+ra,pb+rb));
}

/*! largely stolen from VisRTX. On success returns distance, (object
    space) normal, and interpolation weight */
bool intersectCone(vec3f ro, vec3f rd, float ray_tmin, float ray_tmax,
                   vec3f p0, vec3f p1, float ra, float rb,
                   out float hit_t, out vec3f N, out float lerp_t)
{
  hit_t  = 0.f;
  N      = vec3f(0.f);
  lerp_t = 0.f;

  const vec3f ba = p1 - p0;
  const vec3f oa = ro - p0;
  const vec3f ob = ro - p1;
  const float m0 = dot(ba,ba);
  const float m1 = dot(oa,ba);
  const float m2 = dot(ob,ba);
  const float m3 = dot(rd,ba);

  // caps
  if (m1 < 0.f) {
    if (length2(oa * m3 - rd * m1) < (ra * ra * m3 * m3)) {
      const float t = -m1 / m3;
      if (t > ray_tmin && t < ray_tmax) {
        hit_t  = t;
        N      = -normalize(ba);
        return true;
      }
    }
  } else if (m2 > 0.f) {
    if (length2(ob * m3 - rd * m2) < (rb * rb * m3 * m3)) {
      const float t = -m2 / m3;
      if (t > ray_tmin && t < ray_tmax) {
        hit_t  = t;
        N      = normalize(ba);
        lerp_t = 1.f;
        return true;
      }
    }
  }

  // body
  const float m4 = dot(rd,oa);
  const float m5 = dot(oa,oa);
  const float rr = ra - rb;
  const float hy = m0 + rr * rr;

  const float k2 = m0 * m0 - m3 * m3 * hy;
  const float k1 = m0 * m0 * m4 - m1 * m3 * hy + m0 * ra * (rr * m3 * 1.0f);
  const float k0 = m0 * m0 * m5 - m1 * m1 * hy + m0 * ra * (rr * m1 * 2.0f - m0 * ra);

  const float h = k1 * k1 - k2 * k0;
  if (h < 0.f) return false;

  const float t = (-k1 - sqrt(h)) / k2;
  const float y = m1 + t * m3;
  if (!(y > 0.f && y < m0 && t > ray_tmin && t < ray_tmax))
    return false;
  hit_t  = t;
  N      = normalize(m0 * (m0 * (oa + t * rd) + rr * ba * ra) - ba * hy * y);
  lerp_t = clamp(y/m0,0.f,1.f);
  return true;
}

void Cones_doIntersect(Cones *self)
{
  const int   primID = int(PrimitiveIndex());
  const vec2i idx    = getIndices(self,primID);
  float t, lerp_t;
  vec3f N;
  if (!intersectCone(ObjectRayOrigin(),ObjectRayDirection(),
                     RayTMin(),getRay()->tMax,
                     self->vertices[idx.x],self->vertices[idx.y],
                     self->radii[idx.x],self->radii[idx.y],
                     t,N,lerp_t))
    return;
  if (hitOnInvisibleSide(t)) return;

  const vec3f P = ObjectRayOrigin() + t*ObjectRayDirection();
  HitAttributes hitData = HitAttributes.create();
  hitData.primID         = primID;
  hitData.instID         = getInstanceID();
  hitData.t              = t;
  hitData.objectPosition = P;
  hitData.objectNormal   = vec4f(N,1.f);
  hitData.worldPosition  = transformPointFromObjectToWorldSpace(P);
  hitData.worldShadingNormal
    = normalize(transformNormalFromObjectToWorldSpace(N));

  SegmentInterpolator interpolator;
  interpolator.idx    = idx;
  interpolator.primID = primID;
  interpolator.lerp_t = lerp_t;
  setHitAttributes(hitData,&self->geometry,interpolator);

  commitHit(&self->geometry,hitData);
}

RTC_EXPORT_BOUNDS(Cones,Cones,Cones_getBounds)
RTC_EXPORT_INTERSECT(Cones,Cones,Cones_doIntersect)
