// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/* BARNEY_VOL_FLAT: the split traverse pass runs DDA and Woodcock as one
   loop (dda3Woodcock) so that lanes sample together */
#ifndef BARNEY_VOL_FLAT
# define BARNEY_VOL_FLAT 1
#endif
#ifndef BN_AMR_STAT
# define BN_AMR_STAT(i,n)   /* counters: rtcore/cuda/TraceInterface.h */
#endif

#include "native/common/barney-common.h"
#include "native/DeviceGroup.h"
#include "native/volume/MCGrid.h"
#include "native/volume/Volume.h"
#include "native/geometry/IsoSurface.h"
#include "native/volume/DDA.h"
#include "native/render/World.h"
#include "native/render/OptixGlobals.h"
#include "native/material/DeviceMaterial.h"
#include "native/render/SplitTraceKinds.h"

namespace BARNEY_NS {
  namespace native {

    struct BlockStructuredCuBQLSampler;
    template<typename SFSampler>
    struct MCVolumeAccel : public VolumeAccel 
    {
      struct DD 
      {
        Volume::DD<SFSampler> volume;
        MajorantsGrid::DD     mcGrid;
      };

      // struct PLD {
      struct {
        rtc::Geom  *geom  = 0;
        rtc::Group *group = 0;
      } rtc;
      // };
      // PLD *getPLD(Device *device) 
      // { return &perLogical[device->contextRank()]; } 
      // std::vector<PLD> perLogical;

      DD getDD()
      {
        DD dd;
        dd.volume = volume->getDD(sfSampler);
        dd.mcGrid = majorantsGrid->getDD();
        return dd;
      }

      MCVolumeAccel(Volume *volume,
                    GeomTypeCreationFct creatorFct,
                    const std::shared_ptr<SFSampler> &sfSampler);
      ~MCVolumeAccel() override;

      GeomTypeCreationFct const creatorFct;
    
      void build(bool full_rebuild) override;

      void rebuildMajorantsOnly() override;

      void refreshDeviceData() override;

#if BARNEY_DEVICE_PROGRAM
      /*! optix bounds prog for this class of accels */
      static inline __rtc_device
      void boundsProg(const rtc::TraceInterface &ti,
                      const void *geomData,
                      owl::common::box3f &bounds,
                      const int32_t primID);
      /*! optix isec prog for this class of accels */
      static inline __rtc_device
      void isProg(rtc::TraceInterface &ti);

      /*! VOL_LEGACY: the isec prog above (sample + record the hit).
          VOL_TRAVERSE: split trace kernel; find the first collision and
          report it only, clipped to the current closest hit.
          VOL_RESOLVE: split resolve; shade the recorded collision from a
          single transfer-function sample there (no re-walk). */
      template<int VMODE>
      static BARNEY_PROGRAM_INLINE __rtc_device
      void isProgImpl(rtc::TraceInterface &ti);
#endif 

      bool splitTraceCapable() const override { return true; }
      bool isAmr() const override
      { return std::is_same<SFSampler,BlockStructuredCuBQLSampler>::value; }
    
      MajorantsGrid::SP majorantsGrid;
      const std::shared_ptr<SFSampler> sfSampler;
    };
  
    template<typename SFSampler>
    struct MCIsoSurfaceAccel : public IsoSurfaceAccel 
    {
      struct DD 
      {
        IsoSurface::DD<SFSampler> isoSurface;
        MCGrid::DD mcGrid;
      };
    
      // struct PLD {
      struct {
        rtc::Geom  *geom  = 0;
        rtc::Group *group = 0;
      } rtc;
      // };
      // PLD *getPLD(Device *device) 
      // { return &perLogical[device->contextRank()]; } 
      // std::vector<PLD> perLogical;
    
      DD getDD()
      {
        DD dd;
        dd.isoSurface = isoSurface->getDD(sfSampler);
        // dd.sf     = sfSampler->getDD(device);
        dd.mcGrid = mcGrid->getDD();
        return dd;
      }
    
      MCIsoSurfaceAccel(IsoSurface *isoSurface,
                        GeomTypeCreationFct creatorFct,
                        const std::shared_ptr<SFSampler> &sfSampler);
      ~MCIsoSurfaceAccel() override;

      GeomTypeCreationFct const creatorFct;
    
      void build() override;
    
#if BARNEY_DEVICE_PROGRAM
      /*! optix bounds prog for this class of accels */
      static inline __rtc_device
      void boundsProg(const rtc::TraceInterface &ti,
                      const void *geomData,
                      owl::common::box3f &bounds,
                      const int32_t primID);
      /*! optix isec prog for this class of accels */
      static inline __rtc_device
      void isProg(rtc::TraceInterface &ti);
#endif 
    
      MCGrid::SP       mcGrid;
      const std::shared_ptr<SFSampler> sfSampler;
    };
  
    // ==================================================================
    // INLINE IMPLEMENTATION SECTION
    // ==================================================================
  
    template<typename SFSampler>
    void MCVolumeAccel<SFSampler>::rebuildMajorantsOnly()
    {
      if (!majorantsGrid)
        return;
      if (!volume->sf->mcGrid || !volume->sf->mcGrid->built())
        return;
      if (majorantsGrid->mcGrid != volume->sf->mcGrid)
        // field re-committed since the last build: the next group build
        // creates new majorants
        return;
      majorantsGrid->computeMajorants(volume);
      refreshDeviceData();
    }

    template<typename SFSampler>
    void MCVolumeAccel<SFSampler>::refreshDeviceData()
    {
      // for (auto device : *devices) {
      SetActiveGPU forDuration(this->device);
      // PLD *pld = getPLD(device);
      // if (!pld->geom)
      auto pld = &this->rtc;
      if (!pld->geom)
        return;
      DD dd = getDD();
      pld->geom->setDD(&dd);
      // }
      // for (auto device : *devices)
      device->sbtDirty = true;
    }

    template<typename SFSampler>
    void MCVolumeAccel<SFSampler>::build(bool full_rebuild) 
    {
      auto mcGrid = volume->sf->getMCs();
      if (!majorantsGrid || majorantsGrid->mcGrid != mcGrid)
        // first build, or the field was re-committed and has new macro
        // cells: majorants must refer to those, not the cached ones
        majorantsGrid = std::make_shared<MajorantsGrid>(mcGrid);
      majorantsGrid->computeMajorants(volume);
      sfSampler->build();
    
      // for (auto device : *devices) {
        SetActiveGPU forDuration(device);
      
        // build our own internal per-device data: one geom, and one
        // group that contains it.
        auto pld = &this->rtc;
        // PLD *pld = getPLD(device);
        if (!pld->geom) {
          rtc::GeomType *gt
            = device->geomTypes.get(creatorFct);
          // build a single-prim geometry, that single prim is our
          // entire MC/DDA grid
          pld->geom = gt->createGeom();
          pld->geom->setPrimCount(1);
        }
        rtc::Geom *geom = pld->geom;
        DD dd = getDD();
        geom->setDD(&dd);
      
        if (!pld->group) {
          // now put that into a instantiable group, and build it.
          pld->group = device->rtc->createUserGeomsGroup({geom});
        }
        pld->group->buildAccel();
      
        // now let the actual volume we're building know about the
        // group we just created
        // Volume::PLD *volumePLD = volume->getPLD(device);
        // if (volumePLD->generatedGroups.empty()) 
        //   volumePLD->generatedGroups = { pld->group };
        if (volume->generatedGroups.empty()) 
          volume->generatedGroups = { pld->group };
      // }
    }



    template<typename SFSampler>
    void MCIsoSurfaceAccel<SFSampler>::build() 
    {
      auto device = this->device;
      
      mcGrid = isoSurface->sf->getMCs();
      sfSampler->build();
    
      // for (auto device : *devices) {
      SetActiveGPU forDuration(device);
      
        // build our own internal per-device data: one geom, and one
        // group that contains it.
        // PLD *pld = getPLD(device);
        auto pld = &this->rtc;
        if (!pld->geom) {
          rtc::GeomType *gt
            = device->geomTypes.get(creatorFct);
          // build a single-prim geometry, that single prim is our
          // entire MC/DDA grid
          pld->geom = gt->createGeom();
          pld->geom->setPrimCount(1);
        }
        rtc::Geom *geom = pld->geom;
        DD dd = getDD();
        geom->setDD(&dd);
      
        // IsoSurface::PLD *isoSurfacePLD = isoSurface->getPLD(device);
        // isoSurfacePLD->userGeoms = { geom };
        // if (!pld->group) {
        //   // now put that into a instantiable group, and build it.
        //   pld->group = device->rtc->createUserGeomsGroup({geom});
        // }
        // pld->group->buildAccel();

        // // now let the actual volume we're building know about the
        // // group we just created
        // IsoSurface::PLD *isoSurfacePLD = isoSurface->getPLD(device);
        // if (isoSurfacePLD->generatedGroups.empty()) 
        //   isoSurfacePLD->generatedGroups = { pld->group };

        isoSurface->rtc.userGeoms = { geom };
        if (!pld->group) {
          // now put that into a instantiable group, and build it.
          pld->group = device->rtc->createUserGeomsGroup({geom});
        }
        pld->group->buildAccel();
        if (isoSurface->rtc.generatedGroups.empty()) 
          isoSurface->rtc.generatedGroups = { pld->group };
    }
  
  

    template<typename SFSampler>
    MCVolumeAccel<SFSampler>::
    MCVolumeAccel(Volume *volume,
                  GeomTypeCreationFct creatorFct,
                  const std::shared_ptr<SFSampler> &sfSampler)
      : VolumeAccel(volume),
        sfSampler(sfSampler),
        creatorFct(creatorFct)
    {
      // perLogical.resize(devices->numLogical);
    }

    template<typename SFSampler>
    MCVolumeAccel<SFSampler>::~MCVolumeAccel()
    {
      // for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        auto pld = &this->rtc;
        // PLD *pld = getPLD(device);
        if (pld->group) {
          device->rtc->freeGroup(pld->group);
          pld->group = 0;
        }
        if (pld->geom) {
          device->rtc->freeGeom(pld->geom);
          pld->geom = 0;
        }
      // }
    }

    template<typename SFSampler>
    MCIsoSurfaceAccel<SFSampler>::
    MCIsoSurfaceAccel(IsoSurface *isoSurface,
                      GeomTypeCreationFct creatorFct,
                      const std::shared_ptr<SFSampler> &sfSampler)
      : IsoSurfaceAccel(isoSurface),
        sfSampler(sfSampler),
        creatorFct(creatorFct)
    {
      // perLogical.resize(devices->numLogical);
    }

    template<typename SFSampler>
    MCIsoSurfaceAccel<SFSampler>::~MCIsoSurfaceAccel()
    {
      auto device = this->device;
      // for (auto device : *devices) {
      SetActiveGPU forDuration(device);
        // PLD *pld = getPLD(device);
        auto pld = &this->rtc;
        if (pld->group) {
          device->rtc->freeGroup(pld->group);
          pld->group = 0;
        }
        // iw - do NOT free the geom we created - geometries free their
        // own geoms when they die, if we free here we'll get a double
        // free.
      // }
    }
  
    // ------------------------------------------------------------------
    // device progs: macro-cell accel with DDA traversal
    // ------------------------------------------------------------------

#if BARNEY_DEVICE_PROGRAM && RTC_DEVICE_CODE
    template<typename SFSampler>
    inline __rtc_device
    void MCVolumeAccel<SFSampler>::boundsProg(const rtc::TraceInterface &ti,
                                              const void *geomData,
                                              owl::common::box3f &bounds,
                                              const int32_t primID)
    {
      const DD &self = *(DD*)geomData;
      bounds = self.volume.sfCommon.clipBounds;
    }
  
    template<typename SFSampler>
    inline __rtc_device
    void MCIsoSurfaceAccel<SFSampler>::boundsProg(const rtc::TraceInterface &ti,
                                                  const void *geomData,
                                                  owl::common::box3f &bounds,
                                                  const int32_t primID)
    {
      const DD &self = *(DD*)geomData;
      bounds = self.isoSurface.sfCommon.clipBounds;
    }
  
    template<typename SFSampler>
    inline __rtc_device
    void MCIsoSurfaceAccel<SFSampler>::isProg(rtc::TraceInterface &ti)
    {
      const void *pd = ti.getProgramData();
           
      const DD &self = *(typename MCIsoSurfaceAccel<SFSampler>::DD*)pd;
      const World::DD &world = OptixGlobals::get(ti).world;
      // ray in world space
      Ray &ray = *(Ray*)ti.getPRD();
#ifdef NDEBUG
      const bool dbg = false;
#else
      const bool dbg = ray.dbg();
#endif
    
      box3f bounds = self.isoSurface.sfCommon.worldBounds;
      const box3f clipBounds = self.isoSurface.sfCommon.clipBounds;
      range1f clipRange = { ti.getRayTmin(), ti.getRayTmax() };
    
      // ray in object space
      vec3f obj_org = ti.getObjectRayOrigin();
      vec3f obj_dir = ti.getObjectRayDirection();

      if (dbg) {
        printf("MCIsoAccel isec %f %f %f mcgrid %i %i %i, iso0=%f\n",
               obj_dir.x,
               obj_dir.y,
               obj_dir.z,
               self.mcGrid.dims.x,
               self.mcGrid.dims.y,
               self.mcGrid.dims.z,
               self.isoSurface.isoValue
               );
      }
    
      auto objRay = ray;
      objRay.org = obj_org;
      objRay.dir = obj_dir;

      if (!boxTest(objRay,clipRange,clipBounds))
        return;

      // ------------------------------------------------------------------
      // compute ray in macro cell grid space 
      // ------------------------------------------------------------------
      vec3f mcGridOrigin  = self.mcGrid.gridOrigin;
      vec3f mcGridSpacing = self.mcGrid.gridSpacing;

      vec3f dda_org = obj_org;
      vec3f dda_dir = obj_dir;

      dda_org = (dda_org - mcGridOrigin) * rcp(mcGridSpacing);
      dda_dir = dda_dir * rcp(mcGridSpacing);

      Random rng(ray.rngSeed,hash(ti.getRTCInstanceIndex(),
                                  ti.getGeometryIndex(),
                                  ti.getPrimitiveIndex()));
    
      float tHit = ray.tMax;
      dda3(dda_org,dda_dir,clipRange.upper,
           vec3ui(self.mcGrid.dims),
           [&](const vec3i &cellIdx, float t0, float t1) -> bool
           {
             // macro cells can reach outside the clip bounds
             t0 = max(t0,clipRange.lower);
             t1 = min(t1,clipRange.upper);
             if (t0 >= t1) return true;
             
             float _t0 = t0;
             float _t1 = t1;
             range1f tRange = range1f {t0,min(t1,ray.tMax)};
             if (tRange.lower >= tRange.upper) return true;
                
             range1f valueRange = self.mcGrid.scalarRange(cellIdx);
                
             // scalar values at begin/end of current ray segment
             // (NOT sorted by value as valuerange is!)
             float ff0 = 0.f, ff1 = 0.f;
             if (dbg) printf("dda %i %i %i [%f %f] -> [%f %f]\n",
                             cellIdx.x,
                             cellIdx.y,
                             cellIdx.z,
                             tRange.lower,
                             tRange.upper,
                             valueRange.lower,
                             valueRange.upper);
             auto overlaps = [&](float isoValue)
             {
               return
                 isoValue >= valueRange.lower &&
                 isoValue <= valueRange.upper;
             };
             if (!overlaps(self.isoSurface.isoValue))
               return true;

             auto intersect = [&](float isoValue)
             {
               float t = (isoValue - ff0) / (ff1-ff0);
               t = lerp_l(t,tRange.lower,tRange.upper);
#if 1
               tHit = tRange.lower;
#else
               tHit = min(tHit,t);
#endif
             };
                  
             if (dbg) printf("found mc cell that overlaps range...\n");
             float tt1 = t0;
             vec3f P = obj_org + tt1 * obj_dir;
             ff1 = self.isoSurface.sfSampler.sample(P,dbg);
             int numSteps = 10;

             if (dbg) printf("value at entry t=%f, d=%f\n",
                             tt1,ff1);
             for (int i=1;i<=numSteps;i++) {
               float tt0 = tt1;
               ff0 = ff1;
               tt1 = lerp_l(i/float(numSteps),_t0,_t1);
               P = obj_org + tt1 * obj_dir;
               ff1 = self.isoSurface.sfSampler.sample(P,dbg);

               if (dbg) printf("step %i: value at t=%f, d=%f\n",
                               i,tt1,ff1);
               
               if (isnan(ff0) || isnan(ff1)) continue;
                  
               valueRange.lower = min(ff0,ff1);
               valueRange.upper = max(ff0,ff1);
               tRange = range1f{tt0,tt1};
                  
               if (dbg)
                 printf(" ... t [%f %f] v [ %f %f ]\n",
                        tRange.lower,
                        tRange.upper,
                        valueRange.lower,
                        valueRange.upper);
               if (overlaps(self.isoSurface.isoValue)) {
                 intersect(self.isoSurface.isoValue);
                 if (tHit < ray.tMax) {
                   return false;
                 }
               }
             }

             return true;
           },
           /*NO debug:*/false
           );
      if (tHit >= ray.tMax) return;
    
      // ------------------------------------------------------------------
      // get texture coordinates
      // ------------------------------------------------------------------
      const vec3f osP  = obj_org + tHit * obj_dir;
      vec3f P  = ti.transformPointFromObjectToWorldSpace(osP);
#if 1
      float delta
        = length(bounds.size()) * .1f
        / float(self.mcGrid.dims.x+self.mcGrid.dims.y+self.mcGrid.dims.z);
    
      float fP   = self.isoSurface.sfSampler.sample(osP);
      // iw - this _can_ happen if the interpolated t value just falls
      // between the crack between two hexes (at least numerically
      // so), even if there's no 'real' empty space (and of course,
      // that could be the case, too).
      if (isnan(fP))
        // iw - exiting here may lose the hit with the entire volume
        // even if _just_ this special t value doesn't evaluate. In
        // theory we could jump back to marching and interval
        // searching and still find a valid hit further down the road;
        // but this is a very unlikely case anyway, so probably good
        // enough to just drop this ray as long as it doesn't nan-poison.
        return;
      
      float fPx0 = self.isoSurface.sfSampler.sample(osP+vec3f(-delta,0.f,0.f));
      float fPx1 = self.isoSurface.sfSampler.sample(osP+vec3f(+delta,0.f,0.f));
      float fPy0 = self.isoSurface.sfSampler.sample(osP+vec3f(0.f,-delta,0.f));
      float fPy1 = self.isoSurface.sfSampler.sample(osP+vec3f(0.f,+delta,0.f));
      float fPz0 = self.isoSurface.sfSampler.sample(osP+vec3f(0.f,0.f,-delta));
      float fPz1 = self.isoSurface.sfSampler.sample(osP+vec3f(0.f,0.f,+delta));
      float dx = 2.f;
      float dy = 2.f;
      float dz = 2.f;
      if (isnan(fPx0)) { dx -= 1.f; fPx0 = fP; }
      if (isnan(fPx1)) { dx -= 1.f; fPx1 = fP; }
      if (isnan(fPy0)) { dy -= 1.f; fPy0 = fP; }
      if (isnan(fPy1)) { dy -= 1.f; fPy1 = fP; }
      if (isnan(fPz0)) { dz -= 1.f; fPz0 = fP; }
      if (isnan(fPz1)) { dz -= 1.f; fPz1 = fP; }
      vec3f osN(dx == 0.f ? 0.f : (fPx1-fPx0) / dx,
                dy == 0.f ? 0.f : (fPy1-fPy0) / dy,
                dz == 0.f ? 0.f : (fPz1-fPz0) / dz);
      if (osN == vec3f(0.f) || isnan(osN.x+osN.y+osN.z))
        osN = -normalize(obj_dir);
      vec3f n = ti.transformNormalFromObjectToWorldSpace(osN);
#else
      vec3f osN = - normalize(obj_dir);
      vec3f n   = - normalize(obj_dir);
#endif
      int primID    = ti.getPrimitiveIndex();
      int instID    = ti.getInstanceID();
    
      HitAttributes hitData;
      hitData.worldPosition   = ti.transformPointFromObjectToWorldSpace(osP);
      hitData.worldShadingNormal     = normalize(n);
      hitData.objectPosition  = osP;
      hitData.objectNormal    = make_vec4f(normalize(osN));
      hitData.primID          = primID;
      hitData.instID          = instID;
      hitData.t               = tHit;
      hitData.isShadowRay     = ray.isShadowRay;
      float u = 0.f;
      float v = 0.f;
      auto interpolator
        = [u,v,dbg](const GeometryAttribute::DD &attrib,
                    bool faceVarying) -> vec4f
        {
          return vec4f(1.f);
        };
      self.isoSurface.setHitAttributes(hitData,interpolator,world,dbg);

      const DeviceMaterial &material
        = world.materials[self.isoSurface.materialID];
      
      const float coverage
        = material.coverage(hitData,world.samplers,dbg);
      if (coverage < 1.f) {
        if (rng() > coverage) {
          return;
        }
      }
      material.setHit(ray,hitData,world.samplers,dbg);
      
      ti.reportIntersection(tHit, 0);

      // Write hit IDs for AOV channels
      const OptixGlobals &globals = OptixGlobals::get(ti);
      if (globals.hitIDs) {
        const int rayID
          = ti.getLaunchIndex().x
          + ti.getLaunchDims().x
          * ti.getLaunchIndex().y;
        if (tHit < globals.hitIDs[rayID].depth) {
          globals.hitIDs[rayID].primID = primID;
          globals.hitIDs[rayID].instID
            = globals.world.instIDToUserInstID
            ? globals.world.instIDToUserInstID[instID]
            : instID;
          globals.hitIDs[rayID].objID  = self.isoSurface.userID;
          globals.hitIDs[rayID].depth  = tHit;
        }
      }
    }
  
    template<typename SFSampler>
    inline __rtc_device
    void MCVolumeAccel<SFSampler>::isProg(rtc::TraceInterface &ti)
    { isProgImpl<VOL_LEGACY>(ti); }

    template<typename SFSampler>
    template<int VMODE>
    BARNEY_PROGRAM_INLINE __rtc_device
    void MCVolumeAccel<SFSampler>::isProgImpl(rtc::TraceInterface &ti)
    {
      const void *pd = ti.getProgramData();
           
      const DD &self = *(typename MCVolumeAccel<SFSampler>::DD*)pd;
      const World::DD &world = OptixGlobals::get(ti).world;
      // ray in world space
      Ray &ray = *(Ray*)ti.getPRD();
#ifdef NDEBUG
      enum { dbg = false };
#else
      const bool dbg = ray.dbg();
#endif
    
      const box3f clipBounds = self.volume.sfCommon.clipBounds;
      range1f clipRange = { ti.getRayTmin(), ti.getRayTmax() };
    
      // ray in object space
      vec3f obj_org = ti.getObjectRayOrigin();
      vec3f obj_dir = ti.getObjectRayDirection();

      /* shading tail: record a volume hit at distance tHit with
         transfer-function sample 'sample'. Shared by the legacy pass (at
         the Woodcock collision) and the split resolve pass (at the
         collision the traverse pass recorded). */
      auto onCollision = [&](const float tHit, const vec4f &sample)
      {
        vec3f P_obj = obj_org + tHit * obj_dir;
        vec3f P = ti.transformPointFromObjectToWorldSpace(P_obj);
        vec3f tint = getPos(sample);
        // Emission is added at the collision itself, so it does
        // not depend on volume bounces (multi-scattering).
        vec3f emission = vec3f(0.f);
        if (self.volume.principled.enabled) {
          float scalar = self.volume.sampleScalar(P_obj, dbg);
          emission
            = principledCollisionEmission(scalar,
                                          self.volume.emissionXf,
                                          self.volume.emissionXfActive,
                                          self.volume.principled);
        }
#if BARNEY_USE_MULTI_SCATTERING
        float hitScatteringAlbedo
          = self.volume.principled.enabled
          ? 1.f
          : self.volume.scatteringAlbedo;
        if (reduce_max(emission) > 0.f) {
          ray.setVolumeHitWithEmission(P,
                                       tHit,
                                       tint,
                                       self.volume.anisotropy,
                                       hitScatteringAlbedo,
                                       emission);
        } else {
          ray.setVolumeHit(P,
                           tHit,
                           tint,
                           self.volume.anisotropy,
                           hitScatteringAlbedo);
        }
#else
        if (reduce_max(emission) > 0.f) {
          // isotropic HG with SimplePhase's default 0.7 reflectance:
          // same direct lighting as setVolumeHit(P,t,tint), plus
          // the emission.
          ray.setVolumeHitWithEmission(P,
                                       tHit,
                                       tint,
                                       /*anisotropy*/0.f,
                                       /*scatteringAlbedo*/.7f,
                                       emission);
        } else {
          ray.setVolumeHit(P,
                           tHit,
                           tint);
        }
#endif

        // Write hit IDs for AOV channels on first non-transparent voxel
        const OptixGlobals &globals = OptixGlobals::get(ti);
        if (globals.hitIDs) {
          const int rayID
            = ti.getLaunchIndex().x
            + ti.getLaunchDims().x
            * ti.getLaunchIndex().y;
          if (tHit < globals.hitIDs[rayID].depth) {
            globals.hitIDs[rayID].primID = ti.getPrimitiveIndex();
            globals.hitIDs[rayID].instID
              = globals.world.instIDToUserInstID
              ? globals.world.instIDToUserInstID[ti.getInstanceID()]
              : ti.getInstanceID();
            globals.hitIDs[rayID].objID  = self.volume.userID;
            globals.hitIDs[rayID].depth  = tHit;
          }
        }

        ti.reportIntersection(tHit, 0);
      };

      if constexpr (VMODE == VOL_RESOLVE) {
        // split resolve: re-evaluate the transfer-function sample at the
        // recorded collision -- the same expression Woodcock::sampleRange
        // evaluated there -- and shade it. No DDA, no random numbers: the
        // ray's seed was already advanced by the traverse pass.
        const float tHit = ti.getRayTmax();
#if BARNEY_RTC_CUDA
        const vec2f vs = ti.getTriangleBarycentrics();
        const vec4f sample
          = (vs.y == 1.f)
          ? (isnan(vs.x) ? vec4f(0.f) : self.volume.xf.map(vs.x,dbg))
          : self.volume.sampleAndMap(obj_org+tHit*obj_dir,dbg);
#else
        const vec4f sample = self.volume.sampleAndMap(obj_org+tHit*obj_dir,dbg);
#endif
        onCollision(tHit,sample);
        return;
      }

      auto objRay = ray;
      objRay.org = obj_org;
      objRay.dir = obj_dir;

      if (!boxTest(objRay,clipRange,clipBounds))
        return;
    
      // ------------------------------------------------------------------
      // compute ray in macro cell grid space 
      // ------------------------------------------------------------------
      vec3f mcGridOrigin  = self.mcGrid.gridOrigin;
      vec3f mcGridSpacing = self.mcGrid.gridSpacing;

      vec3f dda_org = obj_org;
      vec3f dda_dir = obj_dir;

      dda_org = (dda_org - mcGridOrigin) * rcp(mcGridSpacing);
      dda_dir = dda_dir * rcp(mcGridSpacing);

      // (advances the ray's seed once per volume test, in traversal order,
      // in both the legacy and the split traverse pass)
      Random rng(ray.rngSeed,hash(ti.getRTCInstanceIndex(),
                                  ti.getGeometryIndex(),0));
      // split traverse pass: nothing is shaded, so ray.tMax is not the
      // current closest hit; clip to the traversal's own tMax instead
      const float rayClip
        = (VMODE == VOL_TRAVERSE) ? ti.getRayTmax() : ray.tMax;
      // only the cells that can be non-empty (majorant > 0)
      if (self.mcGrid.activeHi.x < self.mcGrid.activeLo.x) return;
      BN_AMR_STAT(0,1);
#if BARNEY_VOL_FLAT
      if constexpr (VMODE == VOL_TRAVERSE) {
        // DDA + Woodcock as one loop (see dda3Woodcock); the collision is
        // only reported here (with its scalar), shading is in the resolve
        float lastF = 0.f;
        const float tHit = dda3Woodcock
          (dda_org,dda_dir,clipRange.upper,
           self.mcGrid.activeLo,self.mcGrid.activeHi+vec3i(1),rayClip,
           [&](const vec3i &cellIdx) -> float {
             BN_AMR_STAT(1,1);
             return self.mcGrid.majorant(cellIdx);
           },
           [&](float majorant) -> float {
             const float r = rng();
             return - fastLog(1.f-r)/majorant;
           },
           [&](float t, float majorant) -> bool {
             // macro cells can reach outside the clip bounds (roi)
             if (t < clipRange.lower) return false;
             // = sampleAndMap, keeping the scalar
             lastF = self.volume.sampleScalar(obj_org+t*obj_dir,dbg);
             const vec4f sample = isnan(lastF) ? vec4f(0.f) : self.volume.xf.map(lastF,dbg);
             BN_AMR_STAT(3,1);
             const bool acc = sample.w >= rng()*majorant;
             if (acc) BN_AMR_STAT(13,1);
             return acc;
           });
        if (tHit >= 0.f) {
          ti.reportIntersection(tHit, 0);
#if BARNEY_RTC_CUDA
          ti.setVolumeSample(lastF,true);
#endif
        }
        return;
      }
#endif
      dda3Range(dda_org,dda_dir,clipRange.upper,
           self.mcGrid.activeLo,self.mcGrid.activeHi+vec3i(1),
           [&](const vec3i &cellIdx, float t0, float t1) -> bool
           {
             const float majorant = self.mcGrid.majorant(cellIdx);
             BN_AMR_STAT(1,1);
             if (majorant == 0.f) return true;
             BN_AMR_STAT(2,1);
             // macro cells can reach outside the clip bounds
             t0 = max(t0,clipRange.lower);
             t1 = min(t1,clipRange.upper);
             if (t0 >= t1) return true;
                
             vec4f   sample = 0.f;
             range1f tRange = {t0,min(t1,rayClip)};
             if (!Woodcock::sampleRange(sample,
                                        self.volume,
                                        obj_org,
                                        obj_dir,
                                        tRange,
                                        majorant,
                                        rng,
                                        dbg)) 
               return true;
             if (dbg) printf("woodcock hit sample %f %f %f:%f\n",
                             sample.x,
                             sample.y,
                             sample.z,
                             sample.w);
             if constexpr (VMODE == VOL_TRAVERSE) {
               // geometry only: report the collision, shade in resolve
               ti.reportIntersection(tRange.upper, 0);
#if BARNEY_RTC_CUDA
               ti.setVolumeSample(0.f,false);
#endif
               return false;
             }
             onCollision(tRange.upper,sample);
             return false;
           },
           /*NO debug:*/false
           );
    }
#endif
  }
}
