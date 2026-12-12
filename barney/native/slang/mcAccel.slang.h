// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/mcAccel.slang.h Bounds and intersection programs
    for volumes and iso-surfaces that use macro-cell grid and DDA
    traversal; slang version of native/volume/MCAccelerator.h */

#include "native/slang/userGeom.slang.h"
#include "native/slang/volume.slang.h"

/*! exports all programs for volumes and iso-surfaces over given type of
    sampler */
#define EXPORT_MC_VOLUME(typeName,SamplerType)                          \
  RTC_EXPORT_BOUNDS(typeName,MCVolume<SamplerType>,                     \
                    MCVolume_getBounds<SamplerType>)                    \
  RTC_EXPORT_INTERSECT(typeName,MCVolume<SamplerType>,                  \
                       MCVolume_intersect<SamplerType>)
#define EXPORT_MC_ISOSURFACE(typeName,SamplerType)                      \
  RTC_EXPORT_BOUNDS(typeName,MCIsoSurface<SamplerType>,                 \
                    MCIsoSurface_getBounds<SamplerType>)                \
  RTC_EXPORT_INTERSECT(typeName,MCIsoSurface<SamplerType>,              \
                       MCIsoSurface_intersect<SamplerType>)

box3f MCVolume_getBounds<S : ISampler>(MCVolume<S> *self, int primID)
{ return self->volume.worldBounds; }

box3f MCIsoSurface_getBounds<S : ISampler>(MCIsoSurface<S> *self, int primID)
{ return self->isoSurface.worldBounds; }

/*! create random number generator for this ray, and this primitive */
Random createRandom(Ray *ray, uint primID)
{
  RNGSeed seed = ray->rngSeed;
  Random rng = Random.create(seed,hash(uint(getRTCInstanceIndex()),
                                       GeometryIndex(),
                                       primID));
  ray->rngSeed = seed;
  return rng;
}

float fastLog(float f)
{
  f = (f-1.f)/(f+1.f);
  const float f2 = f*f;
  float s = f;
  f *= f2;
  s += (1.f/3.f)*f;
  f *= f2;
  s += (1.f/5.f)*f;
  return s+s;
}

/*! performs woodcock sampling over given ray interval; if this finds a
    sample it returns true, and sets tRange.upper to the distance to
    that sample */
bool woodcockSampleRange<S : ISampler>(out vec4f sample,
                                       Volume<S> volume,
                                       vec3f org, vec3f dir,
                                       inout range1f tRange,
                                       float majorant,
                                       inout Random rng)
{
  sample = vec4f(0.f);
  float t = tRange.lower;
  while (true) {
    const float r = rng.get();
    t += - fastLog(1.f-r)/majorant;
    if (!(t < tRange.upper))
      return false;
    sample = volume.sampleAndMap(org+t*dir);
    if (sample.w >= rng.get()*majorant) {
      tRange.upper = t;
      return true;
    }
  }
}

void MCVolume_intersect<S : ISampler>(MCVolume<S> *self)
{
  const vec3f obj_org = ObjectRayOrigin();
  const vec3f obj_dir = ObjectRayDirection();
  float t0 = RayTMin();
  float t1 = RayTCurrent();
  if (!boxTest(obj_org,obj_dir,t0,t1,self->volume.worldBounds))
    return;

  const Volume<S>     volume = self->volume;
  const MajorantsGrid mcGrid = self->mcGrid;
  Ray         *ray  = getRay();
  const float  tMax = ray->tMax;
  Random rng = createRandom(ray,0);

  // compute ray in macro cell grid space
  const vec3f rcp_spacing = rcp(mcGrid.grid.gridSpacing);
  for (DDA3 dda
         = DDA3.create((obj_org-mcGrid.grid.gridOrigin)*rcp_spacing,
                       obj_dir*rcp_spacing,
                       t1,mcGrid.grid.dims);
       dda.valid;dda.next()) {
    const float majorant
      = mcGrid.majorants[mcGrid.grid.linearID(dda.cell)];
    if (majorant == 0.f) continue;

    vec4f   sample;
    range1f tRange = range1f(dda.t0,min(dda.t1,tMax));
    if (!woodcockSampleRange(sample,volume,obj_org,obj_dir,
                             tRange,majorant,rng))
      continue;

    const float t_hit = tRange.upper;
    const vec3f P_obj = obj_org + t_hit * obj_dir;
    setVolumeHit(ray,
                 transformPointFromObjectToWorldSpace(P_obj),
                 t_hit,
                 sample.xyz,
                 volume.anisotropy,
                 (volume.principledEnabled != 0)
                 ? 1.f
                 : volume.scatteringAlbedo,
                 volume.collisionEmission(P_obj));
    writeHitIDs(getLinearLaunchIndex(),t_hit,
                int(PrimitiveIndex()),getInstanceID(),volume.userID);
    reportIntersection(t_hit);
    return;
  }
}

struct ConstantInterpolator : IInterpolator {
  vec4f value;
  vec4f interpolate(GeometryAttribute *attribute, bool faceVarying)
  { return value; }
};

/*! half of a central difference: if there's no valid sample use the one
    in the middle, and reduce distance between the samples */
float sampleOr<S : ISampler>(S sfSampler, vec3f P, float fallback,
                             inout float width)
{
  const float f = sfSampler.sample(P);
  if (!isNaN(f)) return f;
  width -= 1.f;
  return fallback;
}

float gradientAlong<S : ISampler>(S sfSampler, vec3f P, vec3f delta, float fP)
{
  float width = 2.f;
  const float f0 = sampleOr(sfSampler,P-delta,fP,width);
  const float f1 = sampleOr(sfSampler,P+delta,fP,width);
  return (width == 0.f) ? 0.f : (f1-f0)/width;
}

/*! find first ray segment that contains the iso-value */
bool findIsoValue<S : ISampler>(S sfSampler, MCGrid mcGrid, float isoValue,
                                vec3f obj_org, vec3f obj_dir,
                                float t1, float tMax,
                                out float t_hit)
{
  t_hit = tMax;
  const vec3f rcp_spacing = rcp(mcGrid.gridSpacing);
  for (DDA3 dda = DDA3.create((obj_org-mcGrid.gridOrigin)*rcp_spacing,
                              obj_dir*rcp_spacing,t1,mcGrid.dims);
       dda.valid;dda.next()) {
    if (dda.t0 >= min(dda.t1,tMax)) continue;
    const range1f cellRange
      = mcGrid.scalarRanges[mcGrid.linearID(dda.cell)];
    if (!(isoValue >= cellRange.lower && isoValue <= cellRange.upper))
      continue;

    const int numSteps = 10;
    float tt1 = dda.t0;
    float ff1 = sfSampler.sample(obj_org + tt1 * obj_dir);
    for (int i=1;i<=numSteps;i++) {
      const float tt0 = tt1;
      const float ff0 = ff1;
      tt1 = lerp_l(i/float(numSteps),dda.t0,dda.t1);
      ff1 = sfSampler.sample(obj_org + tt1 * obj_dir);
      if (isNaN(ff0) || isNaN(ff1)) continue;
      if (isoValue >= min(ff0,ff1) && isoValue <= max(ff0,ff1)
          && tt0 < tMax) {
        t_hit = tt0;
        return true;
      }
    }
  }
  return false;
}

void MCIsoSurface_intersect<S : ISampler>(MCIsoSurface<S> *self)
{
  const vec3f obj_org = ObjectRayOrigin();
  const vec3f obj_dir = ObjectRayDirection();
  const box3f bounds  = self->isoSurface.worldBounds;
  float t0 = RayTMin();
  float t1 = RayTCurrent();
  if (!boxTest(obj_org,obj_dir,t0,t1,bounds))
    return;

  Ray         *ray       = getRay();
  const int    primID    = int(PrimitiveIndex());
  const S      sfSampler = self->isoSurface.sfSampler;
  const MCGrid mcGrid    = self->mcGrid;
  Random rng = createRandom(ray,uint(primID));

  float tHit;
  if (!findIsoValue(sfSampler,mcGrid,self->isoSurface.isoValue,
                    obj_org,obj_dir,t1,ray->tMax,tHit))
    return;

  const vec3f osP = obj_org + tHit * obj_dir;
  const float fP  = sfSampler.sample(osP);
  // iw - this _can_ happen if the interpolated t value just falls
  // between the crack between two hexes (at least numerically
  // so), even if there's no 'real' empty space (and of course,
  // that could be the case, too).
  if (isNaN(fP))
    // iw - exiting here may lose the hit with the entire volume
    // even if _just_ this special t value doesn't evaluate. In
    // theory we could jump back to marching and interval
    // searching and still find a valid hit further down the road;
    // but this is a very unlikely case anyway, so probably good
    // enough to just drop this ray as long as it doesn't nan-poison.
    return;

  const float delta
    = length(bounds.size()) * .1f
    / float(mcGrid.dims.x+mcGrid.dims.y+mcGrid.dims.z);
  vec3f osN
    = vec3f(gradientAlong(sfSampler,osP,vec3f(delta,0.f,0.f),fP),
            gradientAlong(sfSampler,osP,vec3f(0.f,delta,0.f),fP),
            gradientAlong(sfSampler,osP,vec3f(0.f,0.f,delta),fP));
  if (all(osN == vec3f(0.f)) || isNaN(osN.x+osN.y+osN.z))
    osN = -obj_dir;

  HitAttributes hitData = HitAttributes.create();
  hitData.worldPosition  = transformPointFromObjectToWorldSpace(osP);
  hitData.worldShadingNormal
    = normalize(transformNormalFromObjectToWorldSpace(osN));
  hitData.objectPosition = osP;
  hitData.objectNormal   = vec4f(normalize(osN),1.f);
  hitData.primID         = primID;
  hitData.instID         = getInstanceID();
  hitData.t              = tHit;

  ConstantInterpolator interpolator;
  interpolator.value = vec4f(1.f);
  Geometry *geometry = &self->isoSurface.geometry;
  setHitAttributes(hitData,geometry,interpolator);

  const float coverage = getCoverage(getMaterial(geometry),hitData,
                                     getGlobals()->world.samplers);
  if (coverage < 1.f && rng.get() > coverage) return;
  commitHit(geometry,hitData);
}
