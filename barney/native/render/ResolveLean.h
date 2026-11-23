// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! lean triangle resolve (cuda backend): constant-color matte material
    and no normal attribute. The Lambertian albedo and both normals then
    do not depend on the hit attributes, so HitAttributes, the attribute
    scope dispatch and the material switch are skipped. Same FP
    expressions as TrianglesPrograms::resolveDirect + DeviceMaterial::
    setHit + Ray::setHit (bit-identical results). Used by the resolve
    kernel m8 and by the fused resolve+shade kernel. */
#pragma once

#include "native/geometry/Triangles.h"
#include "native/material/DeviceMaterial.h"
#include "native/render/Ray.h"
#include "rtcore/cuda/W8Locality.h"

namespace BARNEY_NS {
  namespace native {
    /*! layout of rtc::TraceInterface::HitRecord (cuda backend; checked
        in traceRays.dev.cu) for the shading TU */
    struct LeanHitRecord {
      vec2f triangleBarycentrics;
      int   primID;
      int   geomID;
      int   instID;
      float tMax;
    };
#if RTC_DEVICE_CODE && BARNEY_RTC_CUDA
    inline __device__
    bool leanMatteQualifies(const DeviceMaterial &material,
                            const Triangles::DD &self)
    {
      return material.type == DeviceMaterial::TYPE_AnariMatte
        && material.anariMatte.color.type == PossiblyMappedParameter::VALUE
        && self.attributes.normalAttribute.scope == GeometryAttribute::INVALID;
    }

    struct LeanHit {
      vec3f P;
      /*! world shading == geometric normal (normalized twice, as setHit) */
      vec3f N;
      vec3f albedo;
    };

    inline __device__
    LeanHit leanMatteResolve(const rtc::InstanceGroup::InstanceRecord &inst,
                             const Triangles::DD &self,
                             const DeviceMaterial &material,
                             int primID, float u, float v)
    {
      LeanHit hit;
      const vec3i triangle = self.indices[primID];
      const vec3f v0 = self.vertices[triangle.x];
      const vec3f v1 = self.vertices[triangle.y];
      const vec3f v2 = self.vertices[triangle.z];
      const vec3f osN = normalize(cross(v1 - v0, v2 - v0));
      const vec3f osP = (1.f-u-v)*v0 + u*v1 + v*v2;
      hit.P = xfmPoint(inst.objectToWorldXfm,osP);
      // worldGeometricNormal == worldShadingNormal here; setHit
      // normalizes both once more before packing them as halfs
      hit.N = normalizeSurfaceNormal
        (normalizeSurfaceNormal
         (xfmVector(inst.worldToObjectXfm.l.transposed(),osN)));
      const vec4f c = rtc::load(material.anariMatte.color.value);
      hit.albedo = isnan(c.x) ? vec3f(0.f) : vec3f(c.x,c.y,c.z);
      return hit;
    }

#if BARNEY_W8_SOUPHIT
    /*! w8: as leanMatteResolve, from the soup slot (v0, e1, e2) the
        traversal tested (W8Locality.h). osN is bit-identical (e1/e2 are
        v1-v0 / v2-v0 as computed by k_gatherTriangles); osP uses
        v0 + e1 / v0 + e2 for v1 / v2 (exact unless v1 - v0 rounded) */
    inline __device__
    LeanHit leanMatteResolveSoup(const rtc::InstanceGroup::InstanceRecord &inst,
                                 const DeviceMaterial &material,
                                 const float4 &A, const float4 &B,
                                 const float4 &C, float u, float v)
    {
      LeanHit hit;
      const vec3f v0(A.x,A.y,A.z), e1(B.x,B.y,B.z), e2(C.x,C.y,C.z);
      const vec3f osN = normalize(cross(e1,e2));
      // v0 + e1 == v1 exactly whenever v1 - v0 was exact (Sterbenz:
      // coordinates within 2x of each other), i.e. nearly always
      const vec3f v1 = v0 + e1, v2 = v0 + e2;
      const vec3f osP = (1.f-u-v)*v0 + u*v1 + v*v2;
      hit.P = xfmPoint(inst.objectToWorldXfm,osP);
      hit.N = normalizeSurfaceNormal
        (normalizeSurfaceNormal
         (xfmVector(inst.worldToObjectXfm.l.transposed(),osN)));
      const vec4f c = rtc::load(material.anariMatte.color.value);
      hit.albedo = isnan(c.x) ? vec3f(0.f) : vec3f(c.x,c.y,c.z);
      return hit;
    }
#endif

    /*! the hit fields as Ray::setHit leaves them (flags = the ray's flag
        bits, whose bsdfType is replaced) */
    inline __device__
    void leanSetHit(Ray &r, const LeanHit &hit, float t)
    {
      r.bsdfType = PackedBSDF::TYPE_Lambertian;
      r.P = hit.P;
      r.shadingNormal = hit.N;
      r.geometricNormal = hit.N;
      r.hitBSDF.lambertian.albedo
        = rtc::float3{hit.albedo.x,hit.albedo.y,hit.albedo.z};
      r.tMax = t;
    }
#endif
  }
}
