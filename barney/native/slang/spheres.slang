// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/spheres.slang Slang version of
    native/geometry/Spheres.dev.cu */

#include "native/slang/userGeom.slang.h"

float safe_eps(float f, float v) { return max(f,1e-6f*abs(v)); }
float safe_eps(float f, vec3f v)
{ return max(f,1e-6f*max(max(abs(v.x),abs(v.y)),abs(v.z))); }

float getRadius(Spheres *self, int primID)
{ return (self->radii != nullptr) ? self->radii[primID] : self->defaultRadius; }

box3f Spheres_getBounds(Spheres *self, int primID)
{
  const vec3f origin = self->origins[primID];
  const float radius = getRadius(self,primID);
  return box3f(origin-radius,origin+radius);
}

void Spheres_doIntersect(Spheres *self)
{
  const int   primID = int(PrimitiveIndex());
  const vec3f center = self->origins[primID];
  const float radius = getRadius(self,primID);

  // with "move the origin" trick; see Ray Tracing Gems 2
  const vec3f dir    = ObjectRayDirection();
  const float t_move = max(0.f,length(center-ObjectRayOrigin())-3.f*radius);
  const vec3f org    = ObjectRayOrigin() + t_move * dir;
  const float t_max  = RayTCurrent() - t_move;
  if (t_max < 0.f) return;
  const float t_min  = max(0.f,RayTMin()-t_move);

  const vec3f oc = org - center;
  const float a  = dot(dir,dir);
  const float b  = dot(oc,dir);
  const float c  = dot(oc,oc) - radius*radius;
  const float discriminant = b*b - a*c;
  if (discriminant < 0.f) return;

  float hit_t = t_max;
  const float t0 = (-b - sqrt(discriminant)) / a;
  if (t0 < hit_t && t0 > t_min) hit_t = t0;
  const float t1 = (-b + sqrt(discriminant)) / a;
  if (t1 < hit_t && t1 > t_min) hit_t = t1;
  if (hit_t >= t_max) return;

  vec3f objectP = /*shifted!*/org + /*shifted!*/hit_t*dir;
  hit_t += t_move;
  if (hitOnInvisibleSide(hit_t)) return;

  const int   instID  = getInstanceID();
  const vec3f worldP  = transformPointFromObjectToWorldSpace(objectP);
  const vec3f objectN
    = all(objectP == center)
    ? vec3f(1.f,0.f,0.f)
    : normalize(objectP - center);

  /* shift object-space hit a bit away from the sphere */
  float eps = 1e-6f;
  eps = safe_eps(eps,radius);
  eps = safe_eps(eps,objectP);
  objectP = center + (radius+eps)*objectN;

  HitAttributes hitData = HitAttributes.create();
  hitData.worldPosition      = worldP;
  hitData.objectPosition     = objectP;
  hitData.worldShadingNormal
    = normalize(transformNormalFromObjectToWorldSpace(objectN));
  hitData.objectNormal       = vec4f(objectN,1.f);
  hitData.primID             = primID;
  hitData.instID             = instID;
  hitData.t                  = hit_t;
  if (self->colors != nullptr)
    hitData.color = vec4f(self->colors[primID],hitData.color.w);

  // doesn't make sense, but anari sdk assumes for spheres
  // per-vtx is same as per-prim
  PerPrimInterpolator interpolator;
  interpolator.primID = primID;
  setHitAttributes(hitData,&self->geometry,interpolator);

  const float coverage = getCoverage(getMaterial(&self->geometry),hitData,
                                     getGlobals()->world.samplers);
  if (coverage < 1.f) {
    Ray *ray = getRay();
    const uint2 r = pcg(uint2(instID,primID));
    // (this mixes into the current seed, it doesn't replace that)
    RNGSeed seed = ray->rngSeed;
    seed.seed(r.x,r.y);
    ray->rngSeed = seed;
    LCG4 rng = LCG4.create(uint(seed.state),uint(seed.state>>32));
    if (rng.get() > coverage) return;
  }
  commitHit(&self->geometry,hitData);
}

RTC_EXPORT_BOUNDS(Spheres,Spheres,Spheres_getBounds)
RTC_EXPORT_INTERSECT(Spheres,Spheres,Spheres_doIntersect)
