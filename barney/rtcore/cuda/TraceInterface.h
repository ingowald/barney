// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// #include <owl/owl.h>
#include "rtcore/cudaCommon/ComputeInterface.h"
#include "rtcore/cuda/TraceKernel.h"
#include "rtcore/cuda/Group.h"

#include "rtcore/cuda/ProgramInterface.h"
#include "rtcore/cudaCommon/Device.h"

#include <cuBQL/bvh.h>
#include <cuBQL/math/Ray.h>
#include <cuBQL/queries/triangleData/Triangle.h>
#include <cuBQL/queries/triangleData/math/rayTriangleIntersections.h>
#include <cuBQL/traversal/rayQueries.h>
#include "rtcore/cuda/TCTrace.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! fallback dispatcher: knows no user geometry kinds */
    struct NoUserGeomDispatch {
      static inline __device__ bool intersect(int kind, TraceInterface &ti)
      { return false; }
      static inline __device__ bool intersectAll(int kind, TraceInterface &ti)
      { return false; }
      static inline __device__ void filterHit(int kind, bool isTriangles,
                                              TraceInterface &ti)
      {}
    };

    inline __device__
    void TraceInterface::traceRay(rtc::AccelHandle _world,
                                  vec3f org,
                                  vec3f dir,
                                  float t0,
                                  float t1,
                                  void *prdPtr)
    { traceRayT<NoUserGeomDispatch>(_world,org,dir,t0,t1,prdPtr); }

    /*! split trace, triangles-only worlds (mode 3): traverse and record
        the closest hit with all traversal state in locals. The generic
        path keeps that state in this TraceInterface, whose address
        escapes into callbacks, so every access is a local-memory load or
        store (ncu: ~10x the local traffic of a standalone cuBQL kernel).
        Same BVH walk and the same triangle test as the generic path. */
    __device__ __forceinline__
    void traceTrianglesOnly(rtc::AccelHandle _world,
                            vec3f org,
                            vec3f dir,
                            float t0,
                            float t1,
                            TraceInterface::HitRecord *hitRecords,
                            int rayIdx,
                            bool terminateOnHit)
    {
      using Triangle3f = cuBQL::triangle_t<float>;
      using RayTriangleIntersection = cuBQL::RayTriangleIntersection_t<float>;

      InstanceGroup::DeviceRecord *model
        = (InstanceGroup::DeviceRecord *)_world;
      TraceInterface::HitRecord h;
      h.primID = -1;
      h.geomID = 0;
      h.instID = -1;
      h.tMax   = t1;
      h.triangleBarycentrics = vec2f(0.f);
      if (!model || !model->instanceRecords) {
        hitRecords[rayIdx] = h;
        return;
      }
      ::cuBQL::ray3f ray((const cuBQL::vec3f&)org,
                         (const cuBQL::vec3f&)dir,
                         t0,t1);
      const InstanceGroup::InstanceRecord *inst = 0;
      int instID = -1;
      auto intersectPrim = [&](uint32_t primIdx) -> float
      {
        const GeomGroup::DeviceRecord &group = inst->group;
        const GeomGroup::Prim prim = group.prims[primIdx];
        const Geom::SBTHeader *header
          = (const Geom::SBTHeader *)(group.sbt + prim.geomID * group.sbtEntrySize);
        const vec3i indices = header->triangles.indices[prim.primID];
        const vec3f v0 = header->triangles.vertices[indices.x];
        const vec3f v1 = header->triangles.vertices[indices.y];
        const vec3f v2 = header->triangles.vertices[indices.z];
        Triangle3f tri;
        tri.a = (const cuBQL::vec3f&)v0;
        tri.b = (const cuBQL::vec3f&)v1;
        tri.c = (const cuBQL::vec3f&)v2;
        RayTriangleIntersection isec;
        if (!isec.compute(ray,tri,false))
          return h.tMax;
        // opaque world, no cut plane: every closer hit is accepted
        h.tMax   = isec.t;
        h.primID = prim.primID;
        h.geomID = prim.geomID;
        h.instID = instID;
        h.triangleBarycentrics = vec2f(isec.u,isec.v);
        // occlusion-only ray: any hit will do, cull everything else
        return terminateOnHit ? -1.f : h.tMax;
      };
      auto enterBlas = [&](cuBQL::ray3f &out_ray,
                           cuBQL::bvh3f &out_bvh,
                           int id)
      {
        instID = id;
        inst = model->instanceRecords + id;
        (vec3f&)out_ray.origin    = xfmPoint(inst->worldToObjectXfm,org);
        (vec3f&)out_ray.direction = xfmVector(inst->worldToObjectXfm,dir);
        out_bvh = {0,0,0,0};
        out_bvh.nodes = inst->group.bvhNodes;
      };
      auto leaveBlas = [&]() -> void { inst = 0; };
      ::cuBQL::shrinkingRayQuery::twoLevel::forEachPrim
          (enterBlas,leaveBlas,intersectPrim,model->bvh,ray);
      hitRecords[rayIdx] = h;
    }

    template<typename UserDispatch>
    __device__ __forceinline__
    void TraceInterface::traceRayT(rtc::AccelHandle _world,
                                   vec3f org,
                                   vec3f dir,
                                   float t0,
                                   float t1,
                                   void *prdPtr)
    {
      bool dbg = false;
      
      using Triangle3f = cuBQL::triangle_t<float>;
      using RayTriangleIntersection = cuBQL::RayTriangleIntersection_t<float>;
      
      if (fabsf(dir.x) < 1e-6f) dir.x = 1e-6f;
      if (fabsf(dir.y) < 1e-6f) dir.y = 1e-6f;
      if (fabsf(dir.z) < 1e-6f) dir.z = 1e-6f;

      /* read the mode into a local before any call: callees receive
         *this, so a member read later could not be constant-folded */
      const int mode = traceMode;
      if (mode == 3) {
        traceTrianglesOnly(_world,org,dir,t0,t1,hitRecords,
                           getLaunchIndex().x
                           + getLaunchDims().x * getLaunchIndex().y,
                           terminateOnHit);
        return;
      }
      const bool traverseOnly
        = (mode == 1 || mode == 3 || mode == 4 || mode == 5);
      prd = prdPtr;
      world.org = org;
      world.dir = dir;
      tMin = t0;
      accepted.tMax = t1;
      accepted.primID = -1;
      accepted.instID = -1;
      acceptedSBT = 0;

      InstanceGroup::DeviceRecord *model
        = (InstanceGroup::DeviceRecord *)_world;
      const int splitRayIdx
        = getLaunchIndex().x + getLaunchDims().x * getLaunchIndex().y;
      if (mode == 2) {
        // ---- resolve: shade the recorded closest hit exactly once
        if (!model || !model->instanceRecords) return;
        const HitRecord h = hitRecords[splitRayIdx];
        if (h.primID < 0) return;
        currentInstance = model->instanceRecords + h.instID;
        object.org = xfmPoint(currentInstance->worldToObjectXfm,world.org);
        object.dir = xfmVector(currentInstance->worldToObjectXfm,world.dir);
        const GeomGroup::DeviceRecord &group = currentInstance->group;
        Geom::SBTHeader *header
          = (Geom::SBTHeader *)(group.sbt + h.geomID * group.sbtEntrySize);
        geomData = header+1;
        current.primID = h.primID;
        current.geomID = h.geomID;
        current.instID = h.instID;
        current.tMax   = h.tMax;
        current.triangleBarycentrics = h.triangleBarycentrics;
        accepted = current;
        rejectThisHit = false;
        if (header->resolve) {
          // user geometry: one program shades the recorded hit
          header->resolve(*this);
        } else {
          // triangles: the legacy any-hit does the shading
          if (header->ah) header->ah(*this);
          if (!rejectThisHit && header->ch) header->ch(*this);
        }
        return;
      }
      // Rejecting invalid instance transforms can leave an empty world.
      if (!model || !model->instanceRecords) {
        if (traverseOnly) hitRecords[splitRayIdx].primID = -1;
        return;
      }
      
      ::cuBQL::ray3f ray((const cuBQL::vec3f&)world.org,
                         (const cuBQL::vec3f&)world.dir,
                         t0,t1);

      auto intersectPrim = [&,this](uint32_t primIdx) -> float
      {
        GeomGroup::DeviceRecord *group 
          = (GeomGroup::DeviceRecord *)&this->currentInstance->group;
        GeomGroup::Prim *prims = group->prims;
        GeomGroup::Prim prim = prims[primIdx];
        current.primID = prim.primID;
        current.geomID = prim.geomID;
        current.tMax = accepted.tMax;
        uint8_t *geomSBT = group->sbt + prim.geomID  * group->sbtEntrySize;
        Geom::SBTHeader *header
          = (Geom::SBTHeader *)geomSBT;
        this->geomData = (header+1);
        if (group->isTrianglesGroup) {
          vec3i indices = header->triangles.indices[prim.primID];
          vec3f v0 = header->triangles.vertices[indices.x];
          vec3f v1 = header->triangles.vertices[indices.y];
          vec3f v2 = header->triangles.vertices[indices.z];

          Triangle3f tri;
          tri.a = (const cuBQL::vec3f&)v0;
          tri.b = (const cuBQL::vec3f&)v1;
          tri.c = (const cuBQL::vec3f&)v2;

          RayTriangleIntersection isec;
          bool hadHit = isec.compute(ray,tri,dbg);
          
          if (!hadHit)
            return accepted.tMax;
          this->current.triangleBarycentrics.x = isec.u;
          this->current.triangleBarycentrics.y = isec.v;
          this->current.tMax = isec.t;
        } else if (mode == 3) {
          // triangles-only split kernel: the host selects it only for
          // worlds without user geometry
          return accepted.tMax;
        } else if (mode == 1 || mode == 4 || mode == 5) {
          // split trace: geometry-only intersection via compile-time
          // dispatch; the host only selects this kernel when every user
          // geometry in the world has a known kind. Only mode 5 includes
          // the (large) volume samplers.
          const bool known
            = (mode == 5)
            ? UserDispatch::intersectAll(header->kind,*this)
            : UserDispatch::intersect(header->kind,*this);
          if (!known)
            return accepted.tMax;
          if (current.tMax >= accepted.tMax)
            return accepted.tMax;
        } else {
          if (header->user.intersect)
            header->user.intersect(*this);
          if (current.tMax >= accepted.tMax)
            return accepted.tMax;
        }
        rejectThisHit = false;
        if (mode == 4 || mode == 5) {
          // filtering split kernel: cut plane + coverage, inline, through
          // the renderer's compile-time hook (no shading, no calls)
          UserDispatch::filterHit(header->kind,group->isTrianglesGroup,
                                  *this);
        } else if (!traverseOnly) {
          if (header->ah) header->ah(*this);
        }
        // modes 1/3: the host selects them only for all-opaque worlds
        // without a cut plane, so no candidate can be rejected and any-hit
        // (shading) is deferred to the resolve pass
        if (!rejectThisHit) {
          accepted.tMax = current.tMax;
          accepted.primID = current.primID;
          accepted.geomID = current.geomID;
          accepted.instID = current.instID;
          accepted.triangleBarycentrics = current.triangleBarycentrics;
          acceptedSBT = header;
          // occlusion-only ray (split modes only): any hit will do
          if (traverseOnly && terminateOnHit) return -1.f;
        }
        return accepted.tMax;
      };
      auto enterBlas = [&,this,model]
        (cuBQL::ray3f &out_ray,
         cuBQL::bvh3f &out_bvh,
         int instID) 
      {
        this->current.instID  = instID;
        this->currentInstance = model->instanceRecords+current.instID;
        this->object.org
          = xfmPoint(currentInstance->worldToObjectXfm,world.org);
        this->object.dir
          = xfmVector(currentInstance->worldToObjectXfm,world.dir);
        (vec3f&)out_ray.origin    = object.org;
        (vec3f&)out_ray.direction = object.dir;
        out_bvh = {0,0,0,0};
        out_bvh.nodes = currentInstance->group.bvhNodes;
      };
      auto leaveBlas = [this]() -> void {
        currentInstance = 0;
      };

      ::cuBQL::shrinkingRayQuery::twoLevel::forEachPrim
          (enterBlas,leaveBlas,intersectPrim,model->bvh,ray);

      if (traverseOnly) {
        HitRecord h;
        h.primID = acceptedSBT ? accepted.primID : -1;
        h.geomID = accepted.geomID;
        h.instID = accepted.instID;
        h.tMax   = accepted.tMax;
        h.triangleBarycentrics = accepted.triangleBarycentrics;
        hitRecords[splitRayIdx] = h;
        return;
      }

      if (acceptedSBT && acceptedSBT->ch) {
        current = accepted;
        this->geomData = (acceptedSBT+1);
        // Restore currentInstance for closestHit transform calls:
        // leaveBlas() zeroed it, but closestHit needs it for
        // object-to-world space transforms.
        this->currentInstance = model->instanceRecords + accepted.instID;
        acceptedSBT->ch(*this);
      }
    }
    
    inline __device__
    vec3f TraceInterface::transformNormalFromObjectToWorldSpace(vec3f v) const
    {
      return xfmVector(currentInstance->worldToObjectXfm.l.transposed(),
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformPointFromObjectToWorldSpace(vec3f v) const
    { 
      return xfmPoint(currentInstance->objectToWorldXfm,
                      (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformVectorFromObjectToWorldSpace(vec3f v) const
    { 
      return xfmVector(currentInstance->objectToWorldXfm.l,
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformNormalFromWorldToObjectSpace(vec3f v) const
    {
      return xfmVector(currentInstance->objectToWorldXfm.l.transposed(),
                       (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformPointFromWorldToObjectSpace(vec3f v) const
    { 
      return xfmPoint(currentInstance->worldToObjectXfm,
                      (const owl::common::vec3f &)v);
    }

    inline __device__
    vec3f TraceInterface::transformVectorFromWorldToObjectSpace(vec3f v) const
    { 
      return xfmVector(currentInstance->worldToObjectXfm.l,
                       (const owl::common::vec3f &)v);
    }
    
  }
}

/* Traverse-only kernels (modes 1,3) are latency bound: occupancy is
   limited by registers, not memory bandwidth, so they get minimum-blocks
   launch bounds (blocks are 16x16=256 threads) that cap their register
   count. Tuned on GB200: the triangles-only kernel (m3) is fastest at 4
   blocks/SM (64 regs, -14% vs uncapped); the user-geometry kernel (m1)
   at 3 (80 regs; at 64 it spills). 0 = compiler's choice. Mode 4 is
   exempt: it calls the register-heavy coverage filter, which a capped
   kernel cannot call. */
#ifndef BARNEY_TRAVERSE_MIN_BLOCKS_TRI
# define BARNEY_TRAVERSE_MIN_BLOCKS_TRI 4
#endif
#ifndef BARNEY_TRAVERSE_MIN_BLOCKS_USER
# define BARNEY_TRAVERSE_MIN_BLOCKS_USER 3
#endif
#if BARNEY_TRAVERSE_MIN_BLOCKS_TRI > 0
# define RTC_CUDA_TRAVERSE_BOUNDS_TRI __launch_bounds__(256,BARNEY_TRAVERSE_MIN_BLOCKS_TRI)
#else
# define RTC_CUDA_TRAVERSE_BOUNDS_TRI
#endif
#if BARNEY_TRAVERSE_MIN_BLOCKS_USER > 0
# define RTC_CUDA_TRAVERSE_BOUNDS_USER __launch_bounds__(256,BARNEY_TRAVERSE_MIN_BLOCKS_USER)
#else
# define RTC_CUDA_TRAVERSE_BOUNDS_USER
#endif

/* one kernel per trace mode; the mode is a literal so the inlined
   traceRay() folds the other modes' paths (and their calls) away */
#if RTC_DEVICE_CODE
# define RTC_CUDA_TRACEKERNEL_M(name,Class,M,BOUNDS)            \
  __global__ BOUNDS                                             \
  void rtc_cuda_run_##name##_m##M(rtc::TraceInterface ti)       \
  {                                                             \
    ti.traceMode = M;                                           \
    Class::run(ti);                                             \
  }
#else
# define RTC_CUDA_TRACEKERNEL_M(name,Class,M,BOUNDS)            \
  __global__ BOUNDS                                             \
  void rtc_cuda_run_##name##_m##M(rtc::TraceInterface ti);
#endif
/* mode 6: tensor-core packet kernel; 1D launch so that a warp is 32
   consecutive rays of the queue (Class::getRay supplies them) */
#if RTC_DEVICE_CODE
# define RTC_CUDA_TCKERNEL(name,Class)                          \
  __global__ __launch_bounds__(32*rtc::tc::WARPS)               \
  void rtc_cuda_run_##name##_m6(rtc::TraceInterface ti)         \
  {                                                             \
    ti.traceMode = 6;                                           \
    rtc::tc::traceKernel<Class>(ti);                            \
  }
#else
# define RTC_CUDA_TCKERNEL(name,Class)                          \
  __global__ __launch_bounds__(32*rtc::tc::WARPS)               \
  void rtc_cuda_run_##name##_m6(rtc::TraceInterface ti);
#endif
#define RTC_CUDA_TRACEKERNEL(name,Class)                        \
  RTC_CUDA_TCKERNEL(name,Class)                                 \
  RTC_CUDA_TRACEKERNEL_M(name,Class,0,)                         \
  RTC_CUDA_TRACEKERNEL_M(name,Class,1,RTC_CUDA_TRAVERSE_BOUNDS_USER) \
  RTC_CUDA_TRACEKERNEL_M(name,Class,2,)                         \
  RTC_CUDA_TRACEKERNEL_M(name,Class,3,RTC_CUDA_TRAVERSE_BOUNDS_TRI) \
  RTC_CUDA_TRACEKERNEL_M(name,Class,4,)                         \
  RTC_CUDA_TRACEKERNEL_M(name,Class,5,)

/* Class::splitTraceMode(h_lpData) is a host function deciding, per
   launch: 0 = legacy kernel (m0); 1 = split pair m1 + m2; 3 = split pair
   with the triangles-only traverse kernel, m3 + m2; 4 = split pair with
   the filtering traverse kernel (cut plane / coverage), m4 + m2; 5 = like
   4 plus macro-cell volumes, m5 + m2; 6 = tensor-core packet kernel for
   coherent rays in triangles-only worlds, m6 + m2 */
#define RTC_CUDA_TRACE_LAUNCH(name,Class,nb,bs,device,ti,h_lpData)     \
  {                                                                     \
    const dim3 _nb{(unsigned)nb.x,(unsigned)nb.y,1u};                   \
    const dim3 _bs{(unsigned)bs.x,(unsigned)bs.y,1u};                   \
    const int _split = Class::splitTraceMode(h_lpData);                 \
    if (_split) {                                                       \
      const size_t n = (size_t)_nb.x*_bs.x*_nb.y*_bs.y;                 \
      ti.hitRecords = (rtc::TraceInterface::HitRecord *)                \
        device->getTraceScratch(n*sizeof(rtc::TraceInterface::HitRecord)); \
      if (_split == 6)                                                  \
        rtc_cuda_run_##name##_m6                                        \
          <<<(unsigned)(n/(32*rtc::tc::WARPS)),32*rtc::tc::WARPS,       \
          0,device->stream>>>(ti);                                      \
      else if (_split == 3)                                             \
        rtc_cuda_run_##name##_m3<<<_nb,_bs,0,device->stream>>>(ti);     \
      else if (_split == 4)                                             \
        rtc_cuda_run_##name##_m4<<<_nb,_bs,0,device->stream>>>(ti);     \
      else if (_split == 5)                                             \
        rtc_cuda_run_##name##_m5<<<_nb,_bs,0,device->stream>>>(ti);     \
      else                                                              \
        rtc_cuda_run_##name##_m1<<<_nb,_bs,0,device->stream>>>(ti);     \
      rtc_cuda_run_##name##_m2<<<_nb,_bs,0,device->stream>>>(ti);       \
    } else {                                                            \
      rtc_cuda_run_##name##_m0<<<_nb,_bs,0,device->stream>>>(ti);       \
    }                                                                   \
  }

#define RTC_EXPORT_TRACE2D(name,Class)                          \
  RTC_CUDA_TRACEKERNEL(name,Class)                              \
  void rtc_cuda_launch_##name(rtc::Device *device,              \
                              ::owl::common::vec2i dims,        \
                              const void *lpData,               \
                              const void *h_lpData)             \
  {                                                             \
    ::owl::common::vec2i bs(16,16);                             \
    ::owl::common::vec2i nb                                     \
        = ::owl::common::divRoundUp(dims,bs);                   \
    rtc::TraceInterface ti;                                     \
    ti.lpData = lpData;                                         \
    RTC_CUDA_TRACE_LAUNCH(name,Class,nb,bs,device,ti,h_lpData)  \
  }                                                             \
  


