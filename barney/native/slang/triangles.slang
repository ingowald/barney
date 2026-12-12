// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


/*! \file native/slang/triangles.slang Slang version of
    native/geometry/Triangles.dev.cu; see there for explanations */

#include "native/slang/trace.slang.h"

struct TriangleInterpolator : IInterpolator {
  vec3i triangle;
  int   primID;
  float u, v;

  vec4f interpolate(GeometryAttribute *attribute, bool faceVarying)
  {
    const vec3i indices
      = faceVarying ? (3*primID+vec3i(0,1,2)) : triangle;
    const AttributeArray array = attribute->fromArray;
    return (1.f-u-v) * array.valueAt(indices.x)
      +         u    * array.valueAt(indices.y)
      +           v  * array.valueAt(indices.z);
  }
};

/*! compute the UV tangent frame of given triangle; returns a tangent
    whose w is 0 if there isn't a valid one */
vec4f computeTangent(GeometryAttribute *uvs, vec3i triangle, int primID,
                     vec3f v0, vec3f v1, vec3f v2, vec3f objectNormal)
{
  const vec4f invalid = vec4f(0.f);
  const int scope = uvs->scope;
  vec3i uvIndices;
  if (scope == SCOPE_PER_VERTEX)
    uvIndices = triangle;
  else if (scope == SCOPE_FACE_VARYING)
    uvIndices = 3*primID+vec3i(0,1,2);
  else
    return invalid;

  const AttributeArray array = uvs->fromArray;
  const vec2f uv0 = array.valueAt(uvIndices.x).xy;
  const vec2f duv1 = array.valueAt(uvIndices.y).xy-uv0;
  const vec2f duv2 = array.valueAt(uvIndices.z).xy-uv0;
  const float det = duv1.x*duv2.y-duv1.y*duv2.x;
  if (!(isFinite(det) && abs(det) > 1e-20f))
    return invalid;
  const vec3f e1 = v1-v0;
  const vec3f e2 = v2-v0;
  const vec3f tangent   = (e1*duv2.y-e2*duv1.y)/det;
  const vec3f bitangent = (e2*duv1.x-e1*duv2.x)/det;
  const float tangentLength2   = dot(tangent,tangent);
  const float bitangentLength2 = dot(bitangent,bitangent);
  if (!(isFinite(tangentLength2) && tangentLength2 > 1e-20f
        && isFinite(bitangentLength2) && bitangentLength2 > 1e-20f))
    return invalid;
  const vec3f T = tangent/sqrt(tangentLength2);
  const float handedness
    = dot(cross(normalize(objectNormal),T),bitangent) < 0.f ? -1.f : 1.f;
  return vec4f(T,handedness);
}

[shader("anyhit")]
void Triangles_anyHit(uniform HitGroupRecord record,
                      inout Payload payload,
                      in BuiltInTriangleIntersectionAttributes attributes)
{
  rtcEnableInfAndNan();
  OptixGlobals *globals = getGlobals();
  Triangles *self = (Triangles *)record.programData;
  const int   rayID  = getLinearLaunchIndex();
  const int   primID = int(PrimitiveIndex());
  const int   instID = getInstanceID();
  const float depth  = RayTCurrent();

  // Cut-plane: reject hits on the invisible side
  if (hitOnInvisibleSide(depth)) {
    IgnoreHit();
    return;
  }
  writeHitIDs(rayID,depth,primID,instID,self->geometry.userID);

  TriangleInterpolator interpolator;
  interpolator.triangle = self->indices[primID];
  interpolator.primID   = primID;
  interpolator.u        = attributes.barycentrics.x;
  interpolator.v        = attributes.barycentrics.y;
  const float u = interpolator.u;
  const float v = interpolator.v;
  const vec3f v0 = self->vertices[interpolator.triangle.x];
  const vec3f v1 = self->vertices[interpolator.triangle.y];
  const vec3f v2 = self->vertices[interpolator.triangle.z];
  const vec3f osN = normalize(cross(v1-v0,v2-v0));
  const vec3f osP = (1.f-u-v)*v0 + u*v1 + v*v2;

  HitAttributes hitData = HitAttributes.create();
  hitData.worldPosition = transformPointFromObjectToWorldSpace(osP);
  hitData.worldGeometricNormal
    = normalizeSurfaceNormal(transformNormalFromObjectToWorldSpace(osN));
  hitData.objectPosition = osP;
  hitData.objectNormal   = vec4f(osN,1.f);
  hitData.primID         = primID;
  hitData.instID         = instID;
  hitData.t              = depth;
  setHitAttributes(hitData,&self->geometry,interpolator);
  hitData.worldShadingNormal
    = normalizeSurfaceNormal(transformNormalFromObjectToWorldSpace
                             (hitData.objectNormal.xyz));

  DeviceMaterial *material
    = globals->world.materials + self->geometry.materialID;
  Sampler *samplers = globals->world.samplers;
  if (hitData.objectTangent.w == 0.f && usesTangentFrame(material)) {
    const vec4f tangent
      = computeTangent(&self->geometry.attributes.attribute[0],
                       interpolator.triangle,primID,v0,v1,v2,
                       hitData.objectNormal.xyz);
    if (tangent.w != 0.f) hitData.objectTangent = tangent;
  }
  if (hitData.objectTangent.w != 0.f) {
    const float handedness = (hitData.objectTangent.w < 0.f) ? -1.f : 1.f;
    hitData.worldTangent
      = vec4f(transformVectorFromObjectToWorldSpace
              (hitData.objectTangent.xyz),
              handedness * globals->world.instanceOrientations[instID]);
  }

  Ray *ray = globals->rays + rayID;
  const float coverage = getCoverage(material,hitData,samplers);
  if (coverage < 1.f) {
    RNGSeed seed = ray->rngSeed;
    seed.next(asuint(osP.x));
    seed.next(asuint(osP.y));
    seed.next(asuint(osP.z));
    Random rng = Random.create(seed,290374u);
    ray->rngSeed = seed;
    if (rng.get() > coverage) {
      IgnoreHit();
      return;
    }
  }
  setMaterialHit(material,ray,hitData,samplers);
}
