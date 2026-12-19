// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/DeviceGroup.h"
#include "native/Object.h"
#include "native/render/Sampler.h"
#include "native/render/DeviceWorld.h"
#include "native/render/WholeWaveIntersectKernel.h"

namespace BARNEY_NS {
  namespace native {

    // struct LDGContext;
    struct DeviceMaterial;
    struct HostMaterial;
    struct Group;
    
    /*! the rendering/path racing related part of a model that describes
      global render settings like light sources, background, envmap,
      etc

      iw - TODO probably want to mege this into LDGContext; this
      already has per-LDG sampler registry etc, so could/should also
      keep this data, too
    */
    struct World : public Object {
      typedef std::shared_ptr<World> SP;

      using DD = DeviceWorld;
      struct {
        EnvMapLight::SP light;
        affine3f        xfm;
      } envMapLight;

      World(Device *device);
      virtual ~World();

      /*! pretty-printer for printf-debugging */
      std::string toString() const override
      { return "World{}"; }

      /*! (re-)builds the instance accel for the current instances */
      void build();

      void set(const std::vector<QuadLight::DD> &quadLights);
      void set(const std::vector<DirLight::DD> &dirLights);
      void set(const std::vector<PointLight::DD> &pointLights);
      void set(const std::vector<SpotLight::DD> &spotLights);
      void set(EnvMapLight::SP envMapLight, const affine3f &xfm);
      void setMotionDeltas(const std::vector<affine3f> &deltas);
      void setInstanceOrientations(const std::vector<affine3f> &transforms);

      void setInstances(Group **groups,
                        const affine3f *xfms,
                        int numInstances);
      void updateInstanceTransforms(const affine3f *xfms, int numInstances);
      void setInstanceAttributes(const std::string &which, const PODData::SP &data);
      void setInstanceMotionDeltas(const affine3f *deltas, int numInstances);
      void updateWorldLightsFromInstances();

      /*! iterate over all instanced groups, and create, for each
          whole-wave kernel attached to a group, a whole wave kernel
          instance with the proper transform */
      void updateWholeWaveInstances();
      void flattenInstancesForDevice(Device *device,
                                     std::vector<rtc::Group *> *rtcGroups,
                                     std::vector<affine3f> &rtcTransforms,
                                     std::vector<int> *inputInstIDs);

      struct {
        std::vector<std::shared_ptr<Group>> groups;
        std::vector<affine3f>  xfms;
        std::vector<int>       userIDs;
      } instances;
      /*! all (transform,kernel) pairs of whole-wave kernels from
          instanced groups; filled in by updateWholeWaveInstances() */
      std::vector<WholeWaveInstance> wholeWaveInstances;
      rtc::Group *instanceGroup = 0;
      /*! returns the instance accel, or 0 if this world has no
          instance group (eg, an empty data group on this rank) */
      rtc::AccelHandle getInstanceAccel()
      {
        if (!instanceGroup) return 0;
        return rtc::getAccelHandle(instanceGroup);
      }
      
      // ------------------------------------------------------------------
      // what this world contains: picks the CUDA trace kernels
      // ------------------------------------------------------------------
      /*! split trace kernels this world can use: 0 = none (legacy), 1 =
          split with user geometry, 3 = split, triangles only, 4 = split
          with an inline per-candidate filter (cut plane and/or
          non-opaque triangle materials), 5 = like 4 with macro-cell
          volumes. Requires split-capable geometry and volume types, and
          opaque materials on user geometry (their coverage logic is not
          split yet). */
      int splitTraceMode(bool cutPlaneActive) const;
      /*! every volume is block-structured AMR and there is no user
          geometry (triangles allowed): the inline AMR kernel (mode 16) */
      bool amrVolumesOnly() const;
      /*! some triangle mesh has a non-opaque material: the filtering
          kernels (modes 4/5) then run stochastic coverage, whose RNG
          advances with traversal order, so shadow rays must not stop at
          their first accepted hit */
      bool needsCoverageFilter() const;
      /*! every geometry is a triangle mesh, no volumes */
      bool trianglesOnly() const;
      /*! no volumes, and every geometry has an AnariMatte material:
          every hit's BSDF is Lambertian (shading kernel specialization) */
      bool allMatte() const;
      /*! triangles only, every material an AnariMatte with a constant
          color, no normal attributes: every hit takes the lean resolve
          (ResolveLean.h), which the shading kernel can then do itself */
      bool leanResolveOnly() const;
      /*! w9d: number of distinct non-triangle geometry types (user
          geometry kinds) in the model. Cached: computed on first use
          after setInstances()/build() (the host asks once per trace
          launch; it only picks m15's block size, so a stale value after
          a group-only change costs speed, never correctness) */
      int numUserGeomTypes() const;
      mutable int cachedNumUserGeomTypes = -1;
#if BARNEY_RTC_CUDA
      /*! every BLAS of this world has a 4-wide BVH */
      bool allBlasWide()
      { return instanceGroup && rtc::allBlasWide(instanceGroup); }
      /*! this world has triangles, all in 4-wide BLASes */
      bool triangleBlasWide()
      { return instanceGroup && rtc::triangleBlasWide(instanceGroup); }
#endif

      PODData::SP instanceAttributes[5];
      PODData::SP instanceUserIDs;
      
      DD getDD();//Device *device);

      // struct PLD {
      struct {
        QuadLight::DD *quadLights = 0;
        int numQuadLights = 0;
        DirLight::DD *dirLights = 0;
        int numDirLights = 0;
        PointLight::DD *pointLights = 0;
        int numPointLights = 0;
        SpotLight::DD *spotLights = 0;
        int numSpotLights = 0;
        float *instanceOrientations = nullptr;
        affine3f *motionDeltas = 0;
        int numMotionDeltas = 0;
      } rtc;
      // };
      // PLD *getPLD(Device *device);
      
      // std::vector<PLD> perLogical;
      // DevGroup::SP const devices;
      // LDGContext *const ldgContext;
    };

  }
}
