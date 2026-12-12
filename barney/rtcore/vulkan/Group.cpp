// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/vulkan/Group.h"
#include "rtcore/vulkan/VulkanContext.h"

namespace BARNEY_NS {
  namespace rtc {

    typedef std::lock_guard<std::recursive_mutex> Lock;

    struct RecycledGeomAccel {
      typedef std::vector<VKNGeomType> Signature;
      Signature            signature;
      std::vector<VKNGeom> geoms;
      VKNAccel             accel = 0;
    };

    struct RecycledInstanceAccel {
      typedef std::vector<VKNAccel> Signature;
      Signature signature;
      VKNAccel  accel = 0;
    };

    /*! list of accels that can be re-used, indexed by what's in
        them. Accesses have to be protected by the context's mutex */
    template<typename T>
    struct RecyclingBin {
      T *get(const typename T::Signature &signature)
      {
        auto it = unused.find(signature);
        if (it == unused.end()) return nullptr;
        T *t = it->second;
        unused.erase(it);
        return t;
      }
      void put(T *t)
      { unused.insert({t->signature,t}); }

      std::multimap<typename T::Signature,T *> unused;
    };
    static RecyclingBin<RecycledGeomAccel>     unusedGeomAccels;
    static RecyclingBin<RecycledInstanceAccel> unusedInstanceAccels;

    rtc::AccelHandle getAccelHandle(Group *ig)
    { return ig->getDD(); }

    // ==================================================================
    // geom group
    // ==================================================================

    GeomGroup::GeomGroup(Device *device,
                         GeomType::Kind kind,
                         const std::vector<Geom *> &geoms)
      : Group(device), kind(kind), geoms(geoms)
    {}

    GeomGroup::~GeomGroup()
    { releaseAccel(); }

    void GeomGroup::releaseAccel()
    {
      if (!accel) return;
      Lock lock(device->context->mutex);
      unusedGeomAccels.put(accel);
      accel = 0;
    }

    void GeomGroup::buildAccel()
    {
      auto context = device->context;
      Lock lock(context->mutex);

      // vulkan can handle empty geometries, but vulkanite can't
      std::vector<Geom *> nonEmpty;
      RecycledGeomAccel::Signature signature;
      for (auto geom : geoms)
        if (geom && !geom->isEmpty()) {
          nonEmpty.push_back(geom);
          signature.push_back(geom->gt->vkn);
        }

      if (accel && accel->signature != signature)
        releaseAccel();
      if (nonEmpty.empty())
        return;

      if (!accel)
        accel = unusedGeomAccels.get(signature);
      if (!accel) {
        accel = new RecycledGeomAccel;
        accel->signature = signature;
        for (auto gt : signature)
          accel->geoms.push_back(vknGeomCreate(gt));
        accel->accel
          = (kind == GeomType::USER)
          ? vknUserGeomsAccelCreate(context->vkn,
                                    (uint32_t)accel->geoms.size(),
                                    accel->geoms.data())
          : vknTrianglesAccelCreate(context->vkn,
                                    (uint32_t)accel->geoms.size(),
                                    accel->geoms.data());
      }

      for (size_t i=0;i<nonEmpty.size();i++) {
        auto geom = nonEmpty[i];
        auto vkn  = accel->geoms[i];
        HitGroupRecord record = {};
        record.programData = (uint64_t)geom->d_programData;
        vknGeomSetData(vkn,&record);
        if (kind == GeomType::USER)
          vknGeomSetPrimCount(vkn,geom->numPrims);
        else {
          vknTrianglesSetVertices(vkn,geom->numVertices,
                                  geom->d_vertices,sizeof(vec3f));
          vknTrianglesSetIndices(vkn,geom->numPrims,
                                 geom->d_indices,sizeof(vec3i));
        }
      }
      vknAccelBuild(accel->accel);
      context->sbtDirty = true;
    }

    // ==================================================================
    // instance group
    // ==================================================================

    InstanceGroup::InstanceGroup(Device *device,
                                 const std::vector<Group *>  &groups,
                                 const std::vector<int>      &instIDs,
                                 const std::vector<affine3f> &xfms)
      : Group(device), groups(groups), instIDs(instIDs), xfms(xfms)
    {
      assert(groups.size() == instIDs.size());
      assert(groups.size() == xfms.size());
    }

    InstanceGroup::~InstanceGroup()
    { releaseAccel(); }

    void InstanceGroup::releaseAccel()
    {
      auto context = device->context;
      Lock lock(context->mutex);
      if (accel) unusedInstanceAccels.put(accel);
      accel = 0;
      context->free(d_world);
      d_world = 0;
      context->free(d_instIDs);
      d_instIDs = 0;
    }

    void InstanceGroup::setTransforms(const std::vector<affine3f> &xfms)
    {
      assert(xfms.size() == groups.size());
      this->xfms = xfms;
    }

    void InstanceGroup::buildAccel()
    {
      auto context = device->context;
      Lock lock(context->mutex);

      RecycledInstanceAccel::Signature signature;
      std::vector<int>         activeInstIDs;
      std::vector<VKNFloat4x3> activeXfms;
      for (size_t i=0;i<groups.size();i++) {
        GeomGroup *gg = dynamic_cast<GeomGroup *>(groups[i]);
        if (!gg || !gg->accel) continue;
        signature.push_back(gg->accel->accel);
        activeInstIDs.push_back(instIDs[i]);
        const affine3f &xfm = xfms[i];
        VKNFloat4x3 rows;
        rows.v[0] = { xfm.l.vx.x, xfm.l.vy.x, xfm.l.vz.x, xfm.p.x };
        rows.v[1] = { xfm.l.vx.y, xfm.l.vy.y, xfm.l.vz.y, xfm.p.y };
        rows.v[2] = { xfm.l.vx.z, xfm.l.vy.z, xfm.l.vz.z, xfm.p.z };
        activeXfms.push_back(rows);
      }

      if (!accel || accel->signature != signature) {
        releaseAccel();
        if (signature.empty()) return;

        accel = unusedInstanceAccels.get(signature);
        if (!accel) {
          accel = new RecycledInstanceAccel;
          accel->signature = signature;
          accel->accel = vknInstanceAccelCreate(context->vkn,
                                                (uint32_t)signature.size(),
                                                signature.data());
          // instance accels reserve SBT space, too.
          context->sbtDirty = true;
        }
        d_instIDs = context->alloc(activeInstIDs.size()*sizeof(int),
                                   activeInstIDs.data());
        d_world   = context->alloc(sizeof(TraversableWorld));
      }

      vknSetTransformsHost(accel->accel,activeXfms.data());
      vknAccelBuild(accel->accel);

      TraversableWorld world;
      world.traversable = vknAccelGetAddress(accel->accel);
      world.instIDs     = (uint64_t)d_instIDs;
      context->copy(d_world,&world,sizeof(world));
    }

  }
}
