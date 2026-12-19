// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Triangles device programs, in a header so the split trace kernels can
   run the coverage filter inline (see native/render/SplitTraceDispatch.h). */
#pragma once

#include <bit>
#include "native/geometry/Triangles.h"
#include "native/render/SplitTraceKinds.h"
#include "rtcore/cuda/W8Locality.h"

namespace BARNEY_NS {
  namespace native {
    namespace triangles_impl {
    
    struct TrianglesPrograms {
#if RTC_DEVICE_CODE
      static inline __rtc_device
      void closestHit(rtc::TraceInterface &rt)
      {}

      /*! phases of the triangle any-hit program:
          ALL      legacy: cut plane, hit IDs, coverage, shading
          FILTER   split trace, in the traverse loop: cut plane, hit IDs,
                   coverage (rejects via ignoreIntersection); no shading
          RESOLVE  split trace, after traversal: hit IDs + shading only;
                   the hit was already accepted (coverage must not run
                   again: it advances the ray's RNG) */
      enum Phase { ALL, FILTER, RESOLVE };

      /*! CONST_COVERAGE: FILTER phase may decide constant-coverage
          materials without building hit attributes (modes 4/13; the
          volume kernel m5 keeps the plain filter, whose code size it is
          sensitive to) */
      /*! If the application did not provide tangents, derive the UV
          frame only for hits whose material actually uses a normal map.
          This avoids a persistent float4 per triangle corner and the much
          larger tangent-generation scratch allocation. */
      static inline __rtc_device
      void deriveMissingTangent(HitAttributes &hitData,
                                const Triangles::DD &self,
                                const DeviceMaterial &material,
                                vec3i triangle, int primID,
                                vec3f v0, vec3f v1, vec3f v2, bool dbg)
      {
        if (!(hitData.objectTangent.w == 0.f && material.usesTangentFrame()))
          return;
        const auto &uvs = self.attributes.attribute[0];
        vec3i uvIndices;
        if (uvs.scope == GeometryAttribute::PER_VERTEX)
          uvIndices = triangle;
        else if (uvs.scope == GeometryAttribute::FACE_VARYING)
          uvIndices = vec3i(3*primID)+vec3i(0,1,2);
        else
          return;
        const vec4f uv0 = uvs.fromArray.valueAt(uvIndices.x,dbg);
        const vec4f uv1 = uvs.fromArray.valueAt(uvIndices.y,dbg);
        const vec4f uv2 = uvs.fromArray.valueAt(uvIndices.z,dbg);
        const float du1 = uv1.x-uv0.x;
        const float dv1 = uv1.y-uv0.y;
        const float du2 = uv2.x-uv0.x;
        const float dv2 = uv2.y-uv0.y;
        const float det = du1*dv2-dv1*du2;
        if (!(isfinite(det) && fabsf(det) > 1e-20f)) return;
        const vec3f e1 = v1-v0;
        const vec3f e2 = v2-v0;
        const vec3f tangent = (e1*dv2-e2*dv1)/det;
        const vec3f bitangent = (e2*du1-e1*du2)/det;
        const float tangentLength2 = dot(tangent,tangent);
        const float bitangentLength2 = dot(bitangent,bitangent);
        if (isfinite(tangentLength2) && tangentLength2 > 1e-20f
            && isfinite(bitangentLength2)
            && bitangentLength2 > 1e-20f) {
          const vec3f T = tangent/sqrtf(tangentLength2);
          const vec3f objectShadingNormal
            = normalize((const vec3f&)hitData.objectNormal);
          const float handedness
            = dot(cross(objectShadingNormal,T),bitangent) < 0.f
            ? -1.f : 1.f;
          hitData.objectTangent
            = vec4f(T.x,T.y,T.z,handedness);
        }
      }

      template<int PHASE, bool CONST_COVERAGE = false>
      static BARNEY_PROGRAM_INLINE __rtc_device
      void anyHitImpl(rtc::TraceInterface &ti)
      {
        auto &ray = *(Ray *)ti.getPRD();

        const OptixGlobals &globals = OptixGlobals::get(ti);
        const World::DD &world = globals.world;
#ifdef NDEBUG
        bool dbg = false;
#else
        bool dbg = ray.dbg();
#endif
        // if (dbg) printf("=======================================================\n");
        auto &self = *(Triangles::DD*)ti.getProgramData();
        const float u = ti.getTriangleBarycentrics().x;
        const float v = ti.getTriangleBarycentrics().y;
        int primID    = ti.getPrimitiveIndex();
        int instID    = ti.getInstanceID();
        float depth   = ti.getRayTmax();

        // Cut-plane: reject hits on the invisible side
        if (PHASE != RESOLVE &&
            OptixGlobals::hitOnInvisibleSide(globals, depth, ti)) {
          ti.ignoreIntersection();
          return;
        }

        // ------------------------------------------------------------------
        if (globals.hitIDs) {
          /* ID buffer rendering writes IDs no matter what transparency */
          const int rayID
            = ti.getLaunchIndex().x
            + ti.getLaunchDims().x
            * ti.getLaunchIndex().y;
          if (depth < globals.hitIDs[rayID].depth) {
            globals.hitIDs[rayID].primID = primID;
            globals.hitIDs[rayID].instID
              = world.instIDToUserInstID
              ? world.instIDToUserInstID[instID]
              : instID;
            globals.hitIDs[rayID].objID  = self.userID;
            globals.hitIDs[rayID].depth  = depth;
          }
        }
        // ------------------------------------------------------------------

        if constexpr (PHASE == FILTER) {
          // coverage() is identically 1 for opaque materials and then
          // neither rejects nor touches the RNG: accept without computing
          // hit attributes
          const DeviceMaterial &mat = world.materials[self.materialID];
          if (mat.alphaMode == AlphaMode::Opaque)
            return;
          // constant coverage: the same coin flip as below (same RNG
          // updates from the object-space hit point) without building
          // the hit attributes
          const float cc = CONST_COVERAGE ? constantCoverage(mat) : -1.f;
          if (CONST_COVERAGE && cc >= 0.f) {
            if (cc < 1.f) {
              vec3f osP;
#if BARNEY_RTC_CUDA && BARNEY_W8_SOUPHIT && BARNEY_W8_FILTERIDS
              if (ti.debugValue) {
                // w8: vertices from the soup slot the traversal just
                // tested (TraceInterface::debugValue, set by the m13
                // filter; v0 + e1 == v1 whenever v1 - v0 was exact)
                const float4 *st = (const float4 *)(uintptr_t)ti.debugValue;
                const float4 A = st[0], B = st[1], C = st[2];
                const vec3f v0(A.x,A.y,A.z);
                const vec3f v1 = v0 + vec3f(B.x,B.y,B.z);
                const vec3f v2 = v0 + vec3f(C.x,C.y,C.z);
                osP = (1.f-u-v)*v0 + u*v1 + v*v2;
              } else
#endif
              {
                const vec3i tri = self.indices[primID];
                osP = (1.f-u-v)*self.vertices[tri.x]
                  + u*self.vertices[tri.y] + v*self.vertices[tri.z];
              }
              ray.rngSeed.next(std::bit_cast<uint32_t>(osP.x));
              ray.rngSeed.next(std::bit_cast<uint32_t>(osP.y));
              ray.rngSeed.next(std::bit_cast<uint32_t>(osP.z));
              Random rng(ray.rngSeed,290374u);
              if (rng() > cc) ti.ignoreIntersection();
            }
            return;
          }
        }
      
        vec3i triangle = self.indices[primID];
        vec3f v0 = self.vertices[triangle.x];
        vec3f v1 = self.vertices[triangle.y];
        vec3f v2 = self.vertices[triangle.z];
        // Geometric face normal is the seed/fallback; a per-vertex
        // vertex.normal (if any) overrides it via normalAttribute in
        // setHitAttributes below, exactly like tangents.
        const vec3f n = normalize(cross(v1 - v0, v2 - v0));
        const vec3f osN = normalize(n);
        // n = ti.transformNormalFromObjectToWorldSpace(n);
        // n = normalize(n);

        // ------------------------------------------------------------------
        // get texture coordinates
        // ------------------------------------------------------------------
        const vec3f osP  = (1.f-u-v)*v0 + u*v1 + v*v2;
        vec3f P  = ti.transformPointFromObjectToWorldSpace(osP);

        HitAttributes hitData;
        hitData.worldPosition   = P;
        hitData.worldGeometricNormal = normalizeSurfaceNormal(
          ti.transformNormalFromObjectToWorldSpace(osN));
        hitData.objectPosition  = osP;
        hitData.objectNormal    = make_vec4f(osN);
        hitData.primID          = primID;
        hitData.instID          = instID;
        hitData.t               = depth;
        hitData.isShadowRay     = ray.isShadowRay;

        auto interpolator
          = [triangle,u,v,primID,dbg](const GeometryAttribute::DD &attrib,
                                      bool faceVarying) -> vec4f
          {
            vec3i indices
              = faceVarying
              ? (vec3i(3*primID)+vec3i(0,1,2))
              : triangle;
            const vec4f value_a = attrib.fromArray.valueAt(indices.x,dbg);
            const vec4f value_b = attrib.fromArray.valueAt(indices.y,dbg);
            const vec4f value_c = attrib.fromArray.valueAt(indices.z,dbg);
            const vec4f ret = (1.f-u-v)*value_a + u*value_b + v*value_c;
            return ret;
          };
        self.setHitAttributes(hitData,interpolator,world,dbg);
        hitData.worldShadingNormal
          = normalizeSurfaceNormal(ti.transformNormalFromObjectToWorldSpace
          ((const vec3f&)hitData.objectNormal));

        const DeviceMaterial &material
          = world.materials[self.materialID];
        deriveMissingTangent(hitData,self,material,triangle,primID,v0,v1,v2,dbg);

        // Tangents transform as vectors (model matrix), unlike normals. w
        // carries glTF handedness; it is interpolated per-vertex so collapse
        // it back to a sign. w==0 means no tangent array was set.
        if (hitData.objectTangent.w != 0.f) {
          const vec3f wt = ti.transformVectorFromObjectToWorldSpace(
            (const vec3f &)hitData.objectTangent);
          const float handedness = (hitData.objectTangent.w < 0.f) ? -1.f : 1.f;
          hitData.worldTangent = make_vec4f(wt);
          // Normals use A^-T without a winding sign. Compensate the frame
          // once here, keeping shared object-space tangents unchanged.
          hitData.worldTangent.w = handedness * world.instanceOrientations[instID];
        }
      
        const float coverage
          = (PHASE == RESOLVE) ? 1.f
          : material.coverage(hitData,world.samplers,dbg);
        if (coverage < 1.f) {
          ray.rngSeed.next(std::bit_cast<uint32_t>(osP.x));
          ray.rngSeed.next(std::bit_cast<uint32_t>(osP.y));
          ray.rngSeed.next(std::bit_cast<uint32_t>(osP.z));
          Random rng(ray.rngSeed,290374u);
          if (rng() > coverage) {
            ti.ignoreIntersection();
            return;
          }
        }
        if constexpr (PHASE == FILTER) return;
        material.setHit(ray,hitData,world.samplers,dbg);
      }

      static inline __rtc_device
      void anyHit(rtc::TraceInterface &ti)
      { anyHitImpl<ALL>(ti); }

#if BARNEY_RTC_CUDA
      /*! triangles are intersected natively, not dispatched by kind */
      static constexpr int splitTraceKind = 0;
      /*! split trace: shade the recorded (already accepted) closest hit */
      static BARNEY_PROGRAM_INLINE __rtc_device
      void resolve(rtc::TraceInterface &ti)
      { anyHitImpl<RESOLVE>(ti); }
      /*! triangles-only resolve kernel (m8): shade a recorded hit
          without the TraceInterface object (whose escaping address
          kept all its state in local memory). Same computation as
          anyHitImpl<RESOLVE>; 'X' maps object space to world space
          (point/normal/vector), as the TraceInterface transforms do. */
      template<typename X>
      static BARNEY_PROGRAM_INLINE __rtc_device
      void resolveDirect(const OptixGlobals &globals, Ray &ray,
                         const Triangles::DD &self,
                         float u, float v, int primID, int instID,
                         float depth, int rayID, const X &x)
      {
        const World::DD &world = globals.world;
        const bool dbg = false;
        if (globals.hitIDs) {
          if (depth < globals.hitIDs[rayID].depth) {
            globals.hitIDs[rayID].primID = primID;
            globals.hitIDs[rayID].instID
              = world.instIDToUserInstID
              ? world.instIDToUserInstID[instID]
              : instID;
            globals.hitIDs[rayID].objID  = self.userID;
            globals.hitIDs[rayID].depth  = depth;
          }
        }
        const vec3i triangle = self.indices[primID];
        const vec3f v0 = self.vertices[triangle.x];
        const vec3f v1 = self.vertices[triangle.y];
        const vec3f v2 = self.vertices[triangle.z];
        const vec3f osN = normalize(cross(v1 - v0, v2 - v0));
        const vec3f osP = (1.f-u-v)*v0 + u*v1 + v*v2;

        HitAttributes hitData;
        hitData.worldPosition   = x.point(osP);
        hitData.worldGeometricNormal = normalizeSurfaceNormal(x.normal(osN));
        hitData.objectPosition  = osP;
        hitData.objectNormal    = make_vec4f(osN);
        hitData.primID          = primID;
        hitData.instID          = instID;
        hitData.t               = depth;
        hitData.isShadowRay     = ray.isShadowRay;
        auto interpolator
          = [triangle,u,v,primID,dbg](const GeometryAttribute::DD &attrib,
                                      bool faceVarying) -> vec4f
          {
            vec3i indices
              = faceVarying
              ? (vec3i(3*primID)+vec3i(0,1,2))
              : triangle;
            const vec4f value_a = attrib.fromArray.valueAt(indices.x,dbg);
            const vec4f value_b = attrib.fromArray.valueAt(indices.y,dbg);
            const vec4f value_c = attrib.fromArray.valueAt(indices.z,dbg);
            return (1.f-u-v)*value_a + u*value_b + v*value_c;
          };
        self.setHitAttributes(hitData,interpolator,world,dbg);
        hitData.worldShadingNormal
          = normalizeSurfaceNormal(x.normal((const vec3f&)hitData.objectNormal));
        const DeviceMaterial &material = world.materials[self.materialID];
        deriveMissingTangent(hitData,self,material,triangle,primID,v0,v1,v2,dbg);
        if (hitData.objectTangent.w != 0.f) {
          const vec3f wt = x.vector((const vec3f &)hitData.objectTangent);
          const float handedness = (hitData.objectTangent.w < 0.f) ? -1.f : 1.f;
          hitData.worldTangent = make_vec4f(wt);
          hitData.worldTangent.w = handedness * world.instanceOrientations[instID];
        }
        material.setHit(ray,hitData,world.samplers,dbg);
      }

      /*! split trace (filtering kernel): accept/reject a candidate */
      static inline __rtc_device
      void filter(rtc::TraceInterface &ti)
      { anyHitImpl<FILTER>(ti); }
      /*! filter with the constant-coverage fast path (modes 4, 13) */
      static inline __rtc_device
      void filterFast(rtc::TraceInterface &ti)
      { anyHitImpl<FILTER,true>(ti); }
#endif
#endif
    };
  
    } // ::triangles_impl
    using triangles_impl::TrianglesPrograms;
  }
}
