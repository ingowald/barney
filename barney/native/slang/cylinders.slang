// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/cylinders.slang Slang version of
    native/geometry/Cylinders.dev.cu */

#include "native/slang/userGeom.slang.h"

box3f Cylinders_getBounds(Cylinders *self, int primID)
{
  const vec2i idx = self->indices[primID];
  const vec3f a   = self->vertices[idx.x];
  const vec3f b   = self->vertices[idx.y];
  const float r   = self->radii[primID];
  return box3f(min(a,b)-r,max(a,b)+r);
}

void Cylinders_doIntersect(Cylinders *self)
{
  // capped
  const int   primID   = int(PrimitiveIndex());
  const vec2i idx      = self->indices[primID];
  const vec3f v0       = self->vertices[idx.x];
  const vec3f v1       = self->vertices[idx.y];
  const float radius   = self->radii[primID];
  const vec3f ray_org  = ObjectRayOrigin();
  const vec3f ray_dir  = ObjectRayDirection();
  const float ray_tmin = RayTMin();
  const float ray_tmax = RayTCurrent();

  const vec3f d   = ray_dir;
  const vec3f s   = v1 - v0; // axis
  const vec3f sxd = cross(s,d);
  const float a   = dot(sxd,sxd); // (s x d)^2
  if (a == 0.f) return;

  const vec3f f   = v0 - ray_org;
  const vec3f sxf = cross(s,f);
  const float ra  = 1.f/a;
  const float ts  = dot(sxd,sxf) * ra; // (sd)(s x f) / (s x d)^2, in ray-space
  const vec3f fp  = f - ts * d; // f' = v0 - closest point to axis

  const float s2   = dot(s,s); // s^2
  const vec3f perp = cross(s,fp); // s x f'
  const float c    = radius*radius * s2 - dot(perp,perp); //  r^2 s^2 - (s x f')^2
  if (c < 0.f) return;

  const float td = sqrt(c * ra);
  const float tube_t0 = ts - td;
  const float tube_t1 = ts + td;

  // clip to cylinder caps
  const float sf = dot(s,f);
  const float sd = dot(s,d);

  float cap_t0 = -1e20f;
  float cap_t1 = +1e20f;
  float cap_t_v0 = cap_t0;
  float cap_t_v1 = cap_t1;
  if (sd == 0.f) {
    if (dot(ray_org-v0,v1-v0) < 0.f) return;
    if (dot(ray_org-v1,v0-v1) < 0.f) return;
  } else {
    const float rsd = 1.f/sd;
    cap_t_v0 = sf * rsd;
    cap_t_v1 = cap_t_v0 + s2 * rsd;
    cap_t0 = min(cap_t_v0,cap_t_v1);
    cap_t1 = max(cap_t_v0,cap_t_v1);
  }

  const float t0 = max(cap_t0,tube_t0);
  const float t1 = min(cap_t1,tube_t1);
  if (t0 > t1) return;

  // normals always point outwards
  float hit_t;
  vec3f objectN;
  bool  hitFromInside = false;
  if (ray_tmin <= t0 && t0 <= ray_tmax) {
    // front side hit:
    hit_t   = t0;
    objectN = (t0 == cap_t0)
      ? ((cap_t0 == cap_t_v0) ? -s : s)
      : (-td * d - fp - (hit_t * sd - sf) / s2 * s);
  } else if (ray_tmin <= t1 && t1 <= ray_tmax) {
    // ray starts inside, and hits the back side
    hit_t   = t1;
    hitFromInside = true;
    objectN = (t1 == cap_t1)
      ? ((cap_t1 == cap_t_v1) ? s : -s)
      : (td * d - fp - (hit_t * sd - sf) / s2 * s);
  } else
    return;
  if (hitOnInvisibleSide(hit_t)) return;

  objectN = normalize(objectN);
  // shift away from the surface, to the side that the ray is on
  const vec3f objectP
    = (ray_org + hit_t * ray_dir)
    + (hitFromInside ? -1e-4f : 1e-4f) * objectN;

  SegmentInterpolator interpolator;
  interpolator.idx    = idx;
  interpolator.primID = primID;
  interpolator.lerp_t = clamp(dot(objectP-v0,s) / s2,0.f,1.f);

  HitAttributes hitData = HitAttributes.create();
  hitData.objectPosition     = objectP;
  hitData.worldPosition      = transformPointFromObjectToWorldSpace(objectP);
  hitData.objectNormal       = vec4f(objectN,1.f);
  hitData.worldShadingNormal
    = normalize(transformNormalFromObjectToWorldSpace(objectN));
  hitData.primID             = primID;
  hitData.instID             = getInstanceID();
  hitData.t                  = hit_t;
  setHitAttributes(hitData,&self->geometry,interpolator);

  commitHit(&self->geometry,hitData);
}

RTC_EXPORT_BOUNDS(Cylinders,Cylinders,Cylinders_getBounds)
RTC_EXPORT_INTERSECT(Cylinders,Cylinders,Cylinders_doIntersect)
