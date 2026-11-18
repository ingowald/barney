// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Spheres device programs, in a header so the split resolve kernel can
   call them inline (see native/render/SplitTraceDispatch.h). */
#pragma once

#include "native/geometry/Spheres.h"
#include "native/render/HitIDs.h"
#include "native/geometry/SpheresIntersect.h"
#include "native/render/OptixGlobals.h"

namespace BARNEY_NS {
  namespace native {
  
    inline __rtc_device
    float spheres_safe_eps(float f, vec3f v)
    {
      return max(f,1e-6f*reduce_max(abs(v)));
    }

    inline __rtc_device
    float spheres_safe_eps(float f, float v)
    {
      return max(f,1e-6f*fabsf(v));
    }
  
  
    struct SpheresPrograms {
#if RTC_DEVICE_CODE 
      static inline __rtc_device
      void bounds(const rtc::TraceInterface &rt,
                  const void *geomData,
                  owl::common::box3f &bounds,  
                  const int32_t primID)
      {
        const Spheres::DD &geom = *(const Spheres::DD *)geomData;
        vec3f origin = geom.origins[primID];
        float radius = geom.radii?geom.radii[primID]:geom.defaultRadius;
        bounds.lower = origin - radius;
        bounds.upper = origin + radius;
      }
    
      static inline __rtc_device
      void closestHit(rtc::TraceInterface &ti)
      {
#if 0
        auto &ray = *(Ray*)ti.getPRD();
        auto &self = *(Spheres::DD*)ti.getProgramData();
        const OptixGlobals &globals = OptixGlobals::get(ti);
        const World::DD &world = globals.world;
        int primID = ti.getPrimitiveIndex();
        int instID = ti.getInstanceID();

#ifdef NDEBUG
        bool dbg = false;
#else
        bool dbg = ray.dbg();
#endif
      
        float t_hit = ti.getRayTmax(); 

        vec3f org = ti.getWorldRayOrigin(); 
        vec3f dir = ti.getWorldRayDirection();
        /*! isec code has temporarily stored object-space hit position
          in ray.P, see below! */
        vec3f objectP = ray.P;
        vec3f worldP = ti.transformPointFromObjectToWorldSpace(objectP);
      
        vec3f objectCenter
          = self.origins[primID];
        vec3f objectN
          = (objectP == objectCenter)
          ? vec3f(0.f,1.f,0.f)
          : (objectP - objectCenter);
        float objectRadius = self.radii?self.radii[primID]:self.defaultRadius;

        /* shift object-space hit a bit away from the sphere */
        float eps = 1e-5f;
        eps = spheres_safe_eps(eps,objectRadius);
        eps = spheres_safe_eps(eps,objectP);
        objectP = objectCenter + (objectRadius+eps)*objectN;
    
        vec3f worldN
          = ti.transformNormalFromObjectToWorldSpace(objectN);

        HitAttributes hitData;
        hitData.worldPosition   = worldP;

        hitData.objectPosition  = objectP;
        hitData.worldShadingNormal     = normalize(worldN);
        hitData.objectNormal    = make_vec4f(normalize(objectN));
        hitData.primID          = primID;
        hitData.instID          = instID;
        hitData.t               = t_hit;
        if (self.colors)
          (vec3f&)hitData.color = self.colors[primID];
    
        auto interpolator = [&](const GeometryAttribute::DD &attrib,
                                bool faceVarying) -> vec4f
        { // doesn't make sense, but anari sdk assumes for spheres
          // per-vtx is same as per-prim
          vec4f v = attrib.fromArray.valueAt(hitData.primID,dbg);
          return v;
        };
        self.setHitAttributes(hitData,interpolator,world,dbg);

        const DeviceMaterial &material
          = world.materials[self.materialID];

        const float coverage
          = material.coverage(hitData,world.samplers,dbg);
        if (coverage < 1.f) {
          ray.rngSeed.next(std::bit_cast<uint32_t>(objectP.x));
          ray.rngSeed.next(std::bit_cast<uint32_t>(objectP.y));
          ray.rngSeed.next(std::bit_cast<uint32_t>(objectP.z));
          Random rng(ray.rngSeed,290374u);
          if (rng() > coverage) {
            ti.ignoreIntersection();
            return;
          }
        }

        
        material.setHit(ray,hitData,world.samplers,dbg);
#endif
      }
  
      static inline __rtc_device
      void anyHit(rtc::TraceInterface &ti)
      {
        /* nothing - already set in isec */
      }
  
      static inline __rtc_device
      void intersect(rtc::TraceInterface &ti)
      {
        float hit_t;
        if (!spheresIntersectGeometry(ti,hit_t)) return;
        // Cut-plane: reject hits on the invisible side
        if (OptixGlobals::hitOnInvisibleSide(OptixGlobals::get(ti), hit_t, ti))
          return;
        shadeHit(ti,hit_t);
      }

      /*! split trace: geometry is intersected by the traverse-only kernel
          (SpheresSplitIntersect); this shades the recorded closest hit
          once. ray.P still holds that hit's object-space position. */
      static constexpr int splitTraceKind = SPLIT_KIND_SPHERES;
      static inline __rtc_device
      void resolve(rtc::TraceInterface &ti)
      {
        shadeHit(ti,ti.getRayTmax());
      }

      /*! coverage, hit attributes, material and hit IDs for a hit at
          world distance hit_t whose object-space position is in ray.P */
      static BARNEY_PROGRAM_INLINE __rtc_device
      void shadeHit(rtc::TraceInterface &ti, float hit_t)
      {
        const int primID = ti.getPrimitiveIndex();
        const auto &self = *(const Spheres::DD*)ti.getProgramData();
        auto &ray = *(Ray*)ti.getPRD();
#ifdef NDEBUG
        bool dbg = false;
#else
        bool dbg = ray.dbg();
#endif
        
        

        // auto &ray = *(Ray*)ti.getPRD();
        // auto &self = *(Spheres::DD*)ti.getProgramData();
        const OptixGlobals &globals = OptixGlobals::get(ti);
        const World::DD &world = globals.world;
        // int primID = ti.getPrimitiveIndex();
        int instID = ti.getInstanceID();

        float t_hit = hit_t;
          
        // vec3f org = ti.getWorldRayOrigin(); 
        // vec3f dir = ti.getWorldRayDirection();
        /*! isec code has temporarily stored object-space hit position
          in ray.P, see below! */
        vec3f objectP = ray.P;
        vec3f worldP = ti.transformPointFromObjectToWorldSpace(objectP);
          
        vec3f objectCenter
          = self.origins[primID];
        vec3f objectN
          = (objectP == objectCenter)
          ? vec3f(1.f,0.f,0.f)
          : normalize(objectP - objectCenter);
        float objectRadius = self.radii?self.radii[primID]:self.defaultRadius;
          
        /* shift object-space hit a bit away from the sphere */
        float eps = 1e-6f;
        eps = spheres_safe_eps(eps,objectRadius);
        eps = spheres_safe_eps(eps,objectP);
        objectP = objectCenter + (objectRadius+eps)*objectN;
    
        vec3f worldN
          = ti.transformVectorFromObjectToWorldSpace(objectN);

        HitAttributes hitData;
        hitData.worldPosition   = worldP;

        hitData.objectPosition  = objectP;
        hitData.worldShadingNormal     = normalize(worldN);
        hitData.objectNormal    = make_vec4f(normalize(objectN));
        hitData.primID          = primID;
        hitData.instID          = instID;
        hitData.t               = t_hit;
        if (self.colors)
          (vec3f&)hitData.color = self.colors[primID];
    
        auto interpolator = [&](const GeometryAttribute::DD &attrib,
                                bool faceVarying) -> vec4f
        { // doesn't make sense, but anari sdk assumes for spheres
          // per-vtx is same as per-prim
          vec4f v = attrib.fromArray.valueAt(hitData.primID,dbg);
          return v;
        };
        self.setHitAttributes(hitData,interpolator,world,dbg);

        const DeviceMaterial &material
          = world.materials[self.materialID];

        const float coverage
          = material.coverage(hitData,world.samplers,dbg);
        if (coverage < 1.f) {
          vec2ui r = pcg(vec2ui(instID,primID));
          ray.rngSeed.seed(r.x,r.y);
          // ray.rngSeed.next(r.x);
          // ray.rngSeed.next(r.y);
          // ray.rngSeed.next(std::bit_cast<uint32_t>(objectP.x)&0xffffff);
          // int x = ray.rngSeed.next(std::bit_cast<uint32_t>(objectP.y)&0xffffff);
          // int y = ray.rngSeed.next(std::bit_cast<uint32_t>(objectP.z)&0xffffff);
          owl::common::LCG<4> rng(uint32_t(ray.rngSeed.state),
                                  uint32_t(ray.rngSeed.state>>32));
          // Random rng(uint32_t(ray.rngSeed.state),uint32_t(ray.rngSeed.state>>32));
          // Random rng(ray.rngSeed,r.y);
          // if (dbg) printf("rng.state %x %x\n",rng.state,rng.state & 0x00FFFFFF);
          // rng();
          // if (dbg) printf("rng.state %x %x\n",rng.state,rng.state & 0x00FFFFFF);
          float f = rng();
          // if (dbg) printf("rng.state %x %x\n",rng.state,rng.state & 0x00FFFFFF);
          // if (dbg) printf("ray.rngseed %x %lx %f cov %f \n",ray.rngSeed,r.y,f,coverage);
          if (f > coverage) {
            // ti.ignoreIntersection();
            return;
          }
        }

          
        material.setHit(ray,hitData,world.samplers,dbg);
          

          
        // ------------------------------------------------------------------
        ti.reportIntersection(hit_t, 0);
        // const OptixGlobals &globals = OptixGlobals::get(ti);
        if (globals.hitIDs) {
          /* ID buffer rendering writes IDs no matter what transparency */
          const World::DD &world = globals.world;
          float depth = hit_t;
          int instID    = ti.getInstanceID();
        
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
            globals.hitIDs[rayID].instID = world.rank;
            globals.hitIDs[rayID].objID  = self.userID;
            globals.hitIDs[rayID].depth  = depth;
          }
        // ------------------------------------------------------------------

        }
      }
#endif
    };
  }
}
