// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/capsules.slang Slang version of
    native/geometry/Capsules.dev.cu */

#include "native/slang/userGeom.slang.h"

/* perform an actual ray-capsule intersection. Code is mostly stolen
   from inigo quielez' shadertoy example, and updated to fit this
   codebase. Note this code is not very numerically stable, so needs
   to be used with the "move-your-origin" trick (see ray tracing
   gems) to work in practice */
bool intersectRoundedCone(// first end-point
                          vec4f a,
                          // second end-point
                          vec4f b,
                          // ray origin
                          vec3f ro,
                          // ray direction
                          vec3f rd,
                          inout float hit_t,
                          inout vec3f isec_normal)
{
  const float ra = a.w;
  const float rb = b.w;
  const vec3f pa = a.xyz;
  const vec3f pb = b.xyz;

  const float dist_ab = length(pa-pb);
  if (dist_ab+ra <= rb) return false;
  if (dist_ab+rb <= ra) return false;

  const vec3f ba = pb - pa;
  const vec3f oa = ro - pa;
  const vec3f ob = ro - pb;
  const float rr = ra - rb;
  const float m0 = dot(ba,ba);
  const float m1 = dot(ba,oa);
  const float m2 = dot(ba,rd);
  const float m3 = dot(rd,oa);
  const float m5 = dot(oa,oa);
  const float m6 = dot(ob,rd);
  const float m7 = dot(ob,ob);

  const float d2 = m0 - rr * rr;
  const float k2 = d2 - m2 * m2;
  if (k2 == 0.f) return false;

  const float k1 = d2 * m3 - m1 * m2 + m2 * rr * ra;
  const float k0 = d2 * m5 - m1 * m1 + m1 * rr * ra * 2.0f - m0 * ra * ra;

  bool hadHit = false;

  const float h = k1 * k1 - k0 * k2;
  if (h < 0.f) return false;
  float t = (-sqrt(h) - k1) / k2;
  const float y = m1 - ra * rr + t * m2;
  if (y > 0.f && y < d2 && t > 1e-6f && t < hit_t) {
    hit_t = t;
    isec_normal = normalize(d2 * (oa + t * rd) - ba * y);
    hadHit = true;
  }

  // Caps.
  const float h1 = m3 * m3 - m5 + ra * ra;
  if (h1 > 0.f) {
    t = -m3 - sqrt(h1);
    if (t > 1e-6f && t < hit_t) {
      hit_t = t;
      isec_normal = normalize((ro + t * rd - pa) / ra);
      hadHit = true;
    }
  }
  const float h2 = m6 * m6 - m7 + rb * rb;
  if (h2 > 0.f) {
    t = -m6 - sqrt(h2);
    if (t > 1e-6f && t < hit_t) {
      hit_t = t;
      isec_normal = normalize((ro + t * rd - pb) / rb);
      hadHit = true;
    }
  }
  return hadHit;
}

/*! bounds for a single capsule, computed as bbox of the two end-cap
    spheres */
box3f getCapsuleBounds(vec4f a, vec4f b)
{
  return box3f(min(a.xyz-a.w,b.xyz-b.w),
               max(a.xyz+a.w,b.xyz+b.w));
}

box3f Capsules_getBounds(Capsules *self, int primID)
{
  const vec2i indices = self->indices[primID];
  return getCapsuleBounds(self->vertices[indices.x],
                          self->vertices[indices.y]);
}

/*! will use the move-your-origin trick to improve numerical robustness
    and call quielez intersector.

    note(iw) this code will NOT properly handle alpha: alpha currently
    gets evaluated only on the point where the ray _enters_ the capsule;
    if that gets evaluated as alpha the ray gets rejected even if it
    might have a non-alpha hit on the back side. */
void Capsules_doIntersect(Capsules *self)
{
  const int   primID = int(PrimitiveIndex());
  const vec2i idx    = self->indices[primID];
  Ray        *ray    = getRay();
  const float tMax   = ray->tMax;

  // get the end points and radii
  const vec4f v0 = self->vertices[idx.x];
  const vec4f v1 = self->vertices[idx.y];

  vec3f ray_org = ObjectRayOrigin();
  const vec3f ray_dir = ObjectRayDirection();

  // set up move-your-origin trick: compute bbox, perform ray-box
  // test, and use the box enter distance as move-your-origin
  // distance
  float t0 = 0.f, t1 = tMax;
  if (!boxTest(ray_org,ray_dir,t0,t1,getCapsuleBounds(v0,v1)))
    return;

  // move just a little bit less in case the ray enters the box just
  // where it touches the prim
  const float t_move = .99f*t0;

  // move the origin forward
  ray_org = ray_org + t_move * ray_dir;
  float hit_t = tMax - t_move;
  vec3f objectN = vec3f(0.f);
  if (!intersectRoundedCone(v0,v1,ray_org,ray_dir,hit_t,objectN))
    // no intersection, ignore
    return;
  if (hit_t < 0.f || hit_t > tMax-t_move)
    // intersection not in valid ray interval, ignore
    return;

  // compute object hit point _before_ moving back the distance -
  // this uses the forward-moved origin with the 'backward'-moved
  // distance, so is the valid position
  const vec3f objectP = ray_org + hit_t * ray_dir;

  // this is the hit distance relative to the _original_ origin
  hit_t += t_move;
  if (hitOnInvisibleSide(hit_t)) return;

  // compute an interpolation weight for the anari-style attribute
  // interpolation
  const float l01 = length(v1.xyz-v0.xyz);
  const float lp0 = length(objectP-v0.xyz);
  SegmentInterpolator interpolator;
  interpolator.idx    = idx;
  interpolator.primID = primID;
  interpolator.lerp_t
    = (l01 < 1e-8f || lp0 < 1e-8f)
    ? 0.f
    : clamp(dot(objectP-v0.xyz,v1.xyz-v0.xyz) / (lp0*l01),0.f,1.f);

  HitAttributes hitData = HitAttributes.create();
  hitData.primID         = primID;
  hitData.instID         = getInstanceID();
  hitData.t              = hit_t;
  hitData.objectPosition = objectP;
  hitData.objectNormal   = vec4f(normalize(objectN),1.f);
  hitData.worldPosition  = transformPointFromObjectToWorldSpace(objectP);
  hitData.worldShadingNormal
    = normalize(transformNormalFromObjectToWorldSpace(objectN));

  // compute a stable epsilon for surface offsetting, and shift the hit
  // point just a little bit off the surface
  const vec3f absP = abs(hitData.worldPosition);
  const float surfOfs_eps
    = 1e-5f * max(1.f,max(absP.x,max(absP.y,absP.z)));
  hitData.worldPosition += surfOfs_eps * hitData.worldShadingNormal;

  setHitAttributes(hitData,&self->geometry,interpolator);

  const float coverage = getCoverage(getMaterial(&self->geometry),hitData,
                                     getGlobals()->world.samplers);
  if (coverage < 1.f) {
    RNGSeed seed = ray->rngSeed;
    Random rng = Random.create(seed,hash(uint(getRTCInstanceIndex()),
                                         GeometryIndex(),
                                         uint(primID)));
    ray->rngSeed = seed;
    if (rng.get() > coverage) return;
  }
  commitHit(&self->geometry,hitData);
}

RTC_EXPORT_BOUNDS(Capsules,Capsules,Capsules_getBounds)
RTC_EXPORT_INTERSECT(Capsules,Capsules,Capsules_doIntersect)
