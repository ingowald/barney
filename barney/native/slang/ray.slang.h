// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

/*! \file native/slang/ray.slang.h Slang equivalent of
    native/render/{Ray,HitIDs,RayQueue}.h. All structs in here are
    shared with the host, and MUST have the same memory layout as their
    C++ counterparts. This includes explicit members for any padding at
    the end of a struct, because slang - unlike C++ - would place the
    next member of an enclosing struct into that padding. The
    BARNEY_BUILD_VULKAN_LAYOUT_TESTS test checks all that; any new
    shared struct has to be added to layouts.inl */

#include "native/slang/bsdf.slang.h"

/*! MUST match RayFlags bitfield in native::Ray. Bits 0..3 are the
    packed BSDF's type */
static const uint RAY_BSDF_TYPE_MASK = 0xf;
static const uint RAY_IN_MEDIUM      = (1<<4);
static const uint RAY_IS_SHADOW_RAY  = (1<<5);
static const uint RAY_CROSSHAIR      = (1<<6);
static const uint RAY_DBG            = (1<<7);

vec3f normalizeSurfaceNormal(vec3f n)
{
  const float scale = reduce_max(abs(n));
  if (scale == 0.f) return n;
  return normalize(n/scale);
}

struct Ray {
  vec3f   org;
  vec3f   dir;
  float   tMax;
  RNGSeed rngSeed;
  vec3f   P;
  /*! half-precision shading normal, half-precision geometric normal,
      and flags */
  uint    normalsAndFlags[4];
  PackedBSDFData hitBSDF;

  uint getFlags() { return normalsAndFlags[3]; }
  [mutating] void setFlag(uint flag, bool value)
  {
    normalsAndFlags[3]
      = value ? (normalsAndFlags[3] | flag) : (normalsAndFlags[3] & ~flag);
  }
  bool getFlag(uint flag) { return (getFlags() & flag) != 0; }

  uint getBSDFType() { return getFlags() & RAY_BSDF_TYPE_MASK; }
  [mutating] void setBSDFType(uint type)
  { normalsAndFlags[3] = (normalsAndFlags[3] & ~RAY_BSDF_TYPE_MASK) | type; }

  bool isShadowRay() { return getFlag(RAY_IS_SHADOW_RAY); }
  bool isInMedium()  { return getFlag(RAY_IN_MEDIUM); }
  bool dbg()         { return getFlag(RAY_DBG); }

  bool hadHit() { return getBSDFType() != BSDF_INVALID; }
  [mutating] void clearHit(float newTMax)
  { setBSDFType(BSDF_INVALID); tMax = newTMax; }

  [mutating] void markAsInvalid() { tMax = -1.f; }
  bool valid() { return tMax > 0.f; }

  [mutating] void setNormals(vec3f N, vec3f Ng)
  {
    normalsAndFlags[0] = packHalf2(N.x,N.y);
    normalsAndFlags[1] = packHalf2(N.z,Ng.x);
    normalsAndFlags[2] = packHalf2(Ng.y,Ng.z);
  }
  vec3f getShadingNormal()
  {
    return safeNormalize(vec3f(unpackHalfLo(normalsAndFlags[0]),
                               unpackHalfHi(normalsAndFlags[0]),
                               unpackHalfLo(normalsAndFlags[1])));
  }
  vec3f getGeometricNormal()
  {
    return safeNormalize(vec3f(unpackHalfHi(normalsAndFlags[1]),
                               unpackHalfLo(normalsAndFlags[2]),
                               unpackHalfHi(normalsAndFlags[2])));
  }

  PackedBSDF getBSDF()
  {
    PackedBSDF bsdf;
    bsdf.data = hitBSDF;
    bsdf.type = getBSDFType();
    return bsdf;
  }
};

/*! store a hit in the given ray. Takes a pointer so we don't have to
    load and store the entire ray. */
void setHit(Ray *ray, vec3f P, vec3f N, float t, PackedBSDF packedBSDF,
            vec3f geometricNormal)
{
  const vec3f n  = normalizeSurfaceNormal(N);
  const vec3f ng = normalizeSurfaceNormal(geometricNormal);
  const vec3f Ng = dot(ng,ng) > 0.f ? ng : n;
  ray->normalsAndFlags[0] = packHalf2(n.x,n.y);
  ray->normalsAndFlags[1] = packHalf2(n.z,Ng.x);
  ray->normalsAndFlags[2] = packHalf2(Ng.y,Ng.z);
  ray->normalsAndFlags[3]
    = (ray->normalsAndFlags[3] & ~RAY_BSDF_TYPE_MASK) | packedBSDF.type;
  ray->hitBSDF = packedBSDF.data;
  ray->tMax    = t;
  ray->P       = P;
}

void setVolumeHit(Ray *ray, vec3f P, float t, vec3f albedo,
                  float anisotropy, float scatteringAlbedo, vec3f emission)
{
  setHit(ray,P,vec3f(0.f),t,
         PackedBSDF.makeHGPhase(albedo,scatteringAlbedo,anisotropy,emission),
         vec3f(0.f));
}

struct HitIDs {
  float depth;
  int   primID;
  int   instID;
  int   objID;
};

struct PathState {
  vec3f throughput;
  int   pixelID;
  float misWeight;
  vec3f missColor;
  float missAlpha;
  int   numDiffuseBounces;
  int   numVolumeBounces;
};

struct SingleQueue {
  Ray       *rays;
  HitIDs    *hitIDs;
  PathState *states;
};

/*! RayQueue::DD */
struct RayQueueCurrentGen {
  HitIDs    *hitIDs;
  Ray       *rays;
  PathState *states;
  int        numActive;
};
struct RayQueueNextGen {
  Ray       *rays;
  PathState *states;
  int       *pNumActive;
};
struct RayQueue {
  RayQueueCurrentGen currentGen;
  RayQueueNextGen    nextGen;
};
