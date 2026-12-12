// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/userGeom.slang.h What all of our user geometry
    types have in common. As on all other backends these do all their
    work in the intersection program: that program fills in the ray's
    hit information right when it reports the hit, and there are no
    any-hit or closest-hit programs */

#include "native/slang/trace.slang.h"

/*! for types where per-vertex is the same as per-primitive */
struct PerPrimInterpolator : IInterpolator {
  int primID;
  vec4f interpolate(GeometryAttribute *attribute, bool faceVarying)
  {
    const AttributeArray array = attribute->fromArray;
    return array.valueAt(primID);
  }
};

/*! for types where each primitive connects two vertices */
struct SegmentInterpolator : IInterpolator {
  vec2i idx;
  int   primID;
  float lerp_t;
  vec4f interpolate(GeometryAttribute *attribute, bool faceVarying)
  {
    const vec2i indices
      = faceVarying ? (2*primID+vec2i(0,1)) : idx;
    const AttributeArray array = attribute->fromArray;
    return (1.f-lerp_t) * array.valueAt(indices.x)
      +         lerp_t  * array.valueAt(indices.y);
  }
};

DeviceMaterial *getMaterial(Geometry *geometry)
{ return getGlobals()->world.materials + geometry->materialID; }

Ray *getRay()
{ return getGlobals()->rays + getLinearLaunchIndex(); }

/*! report given hit, and store it in the ray. MUST only be called with
    hits that are known to be accepted, ie, that are within the current
    ray interval, on the visible side of the cut plane, etc. */
void commitHit(Geometry *geometry, HitAttributes hitData)
{
  setMaterialHit(getMaterial(geometry),getRay(),hitData,
                 getGlobals()->world.samplers);
  writeHitIDs(getLinearLaunchIndex(),hitData.t,
              hitData.primID,hitData.instID,geometry->userID);
  reportIntersection(hitData.t);
}
