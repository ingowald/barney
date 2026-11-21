// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>
#include "rtcore/cudaCommon/ComputeInterface.h"
#include "rtcore/cuda/Geom.h"

namespace BARNEY_NS {
  namespace rtc {

    struct Instance {
      affine3f objectToWorldXfm;
      affine3f worldToObjectXfm;
    };
    
    struct TraceInterface {
      inline __device__ void ignoreIntersection() 
      { rejectThisHit = true; }
      
      /*! the interface that pipeline programs use to talk to / query
        data from the ray tracing core */
      inline __device__ const void *getLaunchParamsPointer();
      
      inline __device__ void reportIntersection(float t, int i) 
      { current.tMax = t; }
      /*! split volume traverse: the scalar sampled at the reported
          collision, kept in the (for volumes unused) barycentrics of the
          hit record, so the resolve pass maps it instead of re-sampling
          the field; y = 1 marks it valid */
      inline __device__ void setVolumeSample(float f, bool valid)
      { current.triangleBarycentrics = vec2f(f, valid ? 1.f : 0.f); }

      inline __device__ void *getPRD() const
      { return prd; }
      
      inline __device__ const void *getProgramData() const
      { return geomData; }
      
      inline __device__ const void *getLPData() const
      { return lpData; }
      
      inline __device__ vec3i getLaunchDims()  const
      {
        return vec3i(blockDim.x*gridDim.x,
                     blockDim.y*gridDim.y,
                     blockDim.z*gridDim.z);
      }
      
      inline __device__ vec3i getLaunchIndex() const
      {
        return vec3i(threadIdx.x+blockIdx.x*blockDim.x,
                     threadIdx.y+blockIdx.y*blockDim.y,
                     threadIdx.z+blockIdx.z*blockDim.z);
      }

      inline __device__ vec2f getTriangleBarycentrics() const
      { return current.triangleBarycentrics; }

      inline __device__ int getGeometryIndex() const
      { return current.geomID; }
      
      inline __device__ int getPrimitiveIndex() const
      { return current.primID; }
      
      inline __device__ int getInstanceID() const
      { return currentInstance->ID; }
      
      inline __device__ int getRTCInstanceIndex() const
      { return current.instID; }
      
      inline __device__ float getRayTmax() const
      { return current.tMax; }
      
      inline __device__ float getRayTmin() const
      { return tMin; }

      inline __device__ vec3f getObjectRayDirection() const
      { return object.dir; }
      
      inline __device__ vec3f getObjectRayOrigin() const
      { return object.org; }
      
      inline __device__ vec3f getWorldRayDirection() const
      { return world.dir; }
      
      inline __device__ vec3f getWorldRayOrigin() const
      { return world.org; }
      
      inline __device__
      vec3f transformNormalFromObjectToWorldSpace(vec3f v) const;
      
      inline __device__
      vec3f transformPointFromObjectToWorldSpace(vec3f v) const;
      
      inline __device__
      vec3f transformVectorFromObjectToWorldSpace(vec3f v) const;
      
      inline __device__
      vec3f transformNormalFromWorldToObjectSpace(vec3f v) const;
      
      inline __device__
      vec3f transformPointFromWorldToObjectSpace(vec3f v) const;
      
      inline __device__
      vec3f transformVectorFromWorldToObjectSpace(vec3f v) const;
      
      inline __device__
      void traceRay(rtc::AccelHandle world,
                    vec3f org,
                    vec3f dir,
                    float t0,
                    float t1,
                    void *prdPtr);

      /*! same as traceRay(), but in the split trace kernel user geometry
          is intersected through UserDispatch::intersect(kind,ti) -- a
          compile-time switch supplied by the renderer -- instead of a
          function pointer, so the kernel stays free of indirect calls */
      template<typename UserDispatch>
      inline __device__
      void traceRayT(rtc::AccelHandle world,
                     vec3f org,
                     vec3f dir,
                     float t0,
                     float t1,
                     void *prdPtr,
                     /*! cut-only kernels (modes 9, 12): reject hits with
                         dot(xyz, P) + w < 0; w <= -1e28: no cut plane.
                         An argument, not a member: the generic kernels
                         keep this object in local memory */
                     vec4f cutPlane = vec4f(0.f,0.f,0.f,-1e30f));
      
      inline __device__
      bool intersectTriangle(const vec3f v0,const vec3f v1,const vec3f v2, bool dbg=false);
      
      // launch params
      const void  *lpData;
      
      // ray/traversal state:
      void  *prd;
      const void  *geomData;
      uint64_t debugValue = 0;
      float  tMin;
      Geom::SBTHeader *acceptedSBT;
      struct {
        vec2f  triangleBarycentrics;
        int    primID;
        int    geomID;
        int    instID;
        float  tMax;
      } current, accepted;
      struct {
        vec3f org;
        vec3f dir;
      } world, object;
      const InstanceGroup::InstanceRecord *currentInstance;
      bool rejectThisHit;

      /*! split trace: 0 = legacy (shading runs inside traversal),
          1 = traverse only and record the closest hit (user geometry
          through compile-time dispatch), 3 = like 1 for worlds without
          user geometry (smaller kernel), 4 = like 1 plus an inline
          per-candidate filter (cut plane, coverage), 5 = like 4 plus
          macro-cell volumes, 2 = resolve:
          re-create the hit state from the record and shade it exactly
          once. Each mode has its own kernel that sets this to a literal,
          so the other modes' paths (and their calls) fold away. */
      struct HitRecord {
        vec2f triangleBarycentrics;
        int   primID;
        int   geomID;
        int   instID;
        float tMax;
      };
      int        traceMode  = 0;
      HitRecord *hitRecords = 0;
      /*! split trace: stop traversal at the first accepted hit (set per
          ray by the renderer for occlusion-only rays in opaque worlds) */
      bool       terminateOnHit = false;
    };

  }
}

#define RTC_DECLARE_GLOBALS(ignore) /* ignore */

namespace BARNEY_NS {
  namespace rtc {
    /*! a user-geometry program set opts into the split trace path by
        declaring 'static constexpr int splitTraceKind' (> 0) and a
        'static void resolve(TraceInterface&)'; everything else is kind 0
        and forces the legacy kernel */
    template<typename T, typename = void>
    struct SplitTraceTraits {
      static constexpr int kind = 0;
#if RTC_DEVICE_CODE
      static inline __device__ ResolveProg resolve() { return 0; }
#endif
    };
    template<typename T>
    struct SplitTraceTraits<T,std::void_t<decltype(T::splitTraceKind)>> {
      static constexpr int kind = T::splitTraceKind;
#if RTC_DEVICE_CODE
      static inline __device__ ResolveProg resolve() { return T::resolve; }
#endif
    };
  }
}





#if RTC_DEVICE_CODE
# define RTC_CUDA_USERGEOM_KERNELS(name,type,has_ah,has_ch)             \
  __device__ void                                                       \
  _rtc_cuda_boundsFunc__##name(const void *geom,                        \
                               owl::common::box3f &result,              \
                               int primID)                              \
  {                                                                     \
    rtc::TraceInterface ti;                                             \
    type::bounds(ti,geom,result,primID);                                \
  }                                                                     \
  __global__ void                                                       \
  _rtc_cuda_boundsFuncKernel__##name(const void *geom,                  \
                                     owl::common::box3f *boundsArray,   \
                                     int numPrims)                      \
  {                                                                     \
    uint32_t blockIndex                                                 \
      = blockIdx.x                                                      \
      + blockIdx.y * gridDim.x                                          \
      + blockIdx.z * gridDim.x * gridDim.y;                             \
    uint32_t primID                                                     \
      = threadIdx.x + blockDim.x*threadIdx.y                            \
      + blockDim.x*blockDim.y*blockIndex;                               \
    if (primID < numPrims) {                                            \
      _rtc_cuda_boundsFunc__##name(geom,boundsArray[primID],primID);    \
    }                                                                   \
  }                                                                     \
  __global__                                                            \
  void rtc_cuda_writeAddresses_##name(rtc::Geom::SBTHeader *h)          \
  {                                                                     \
    h->ah = has_ah?type::anyHit:0;                                      \
    h->ch = has_ch?type::closestHit:0;                                  \
    h->user.intersect = type::intersect;                                \
    h->resolve = rtc::SplitTraceTraits<type>::resolve();                \
    h->kind = rtc::SplitTraceTraits<type>::kind;                        \
  }                                                                     
#else
# define RTC_CUDA_USERGEOM_KERNELS(name,type,has_ah,has_ch)             \
  __global__ void                                                       \
  _rtc_cuda_boundsFuncKernel__##name(const void *geom,                  \
                                     owl::common::box3f *boundsArray,   \
                                     int numPrims);                     \
  __global__                                                            \
  void rtc_cuda_writeAddresses_##name(rtc::Geom::SBTHeader *h);
#endif
                                                



#define RTC_EXPORT_USER_GEOM(name,DD,type,has_ah,has_ch)                \
  RTC_CUDA_USERGEOM_KERNELS(name,type,has_ah,has_ch);                   \
  extern "C" void                                                       \
  _rtc_cuda_writeBounds__##name(rtc::Device *device,                    \
                                const void *geom,                       \
                                owl::common::box3f *boundsArray,        \
                                int numPrims)                           \
  {                                                                     \
    if (numPrims == 0) return;                                          \
    int bs = 1024;                                                      \
    int nb = owl::common::divRoundUp(numPrims,bs);                      \
    _rtc_cuda_boundsFuncKernel__##name<<<nb,bs,0,device->stream>>>      \
      (geom,boundsArray,numPrims);                                      \
  }                                                                     \
  rtc::GeomType *createGeomType_##name(rtc::Device *device)             \
  {                                                                     \
    rtc::SetActiveGPU forDuration(device);                              \
    rtc::Geom::SBTHeader *h;                                            \
    BARNEY_CUDA_CALL(Malloc((void **)&h,sizeof(*h)));                   \
    rtc_cuda_writeAddresses_##name<<<1,32>>>(h);                        \
    device->sync();                                                     \
    rtc::Geom::SBTHeader hh;                                            \
    BARNEY_CUDA_CALL(Memcpy(&hh,h,sizeof(hh),cudaMemcpyDefault));       \
    BARNEY_CUDA_CALL(Free(h));                                          \
    rtc::UserGeomType *ugt = new rtc::UserGeomType                      \
      (device,                                                          \
       sizeof(DD),                                                      \
       _rtc_cuda_writeBounds__##name,                                   \
       hh.user.intersect,                                               \
       hh.ah,                                                           \
       hh.ch                                                            \
       );                                                               \
    ugt->resolve = hh.resolve;                                          \
    ugt->kind = hh.kind;                                                \
    return ugt;                                                         \
  }


#if RTC_DEVICE_CODE
# define RTC_CUDA_TRIANGLES_WRITEADDR(name,Programs,has_ah,has_ch)      \
  __global__                                                            \
  void rtc_cuda_writeAddresses_##name(rtc::Geom::SBTHeader *h)          \
  {                                                                     \
    h->ah = has_ah?Programs::anyHit:0;                                  \
    h->ch = has_ch?Programs::closestHit:0;                              \
    h->resolve = rtc::SplitTraceTraits<Programs>::resolve();            \
  }                                                                     
#else
# define RTC_CUDA_TRIANGLES_WRITEADDR(name,Programs,has_ah,has_ch)      \
  __global__                                                            \
  void rtc_cuda_writeAddresses_##name(rtc::Geom::SBTHeader *h);
#endif

#define RTC_EXPORT_TRIANGLES_GEOM(name,DD,Programs,has_ah,has_ch)       \
  RTC_CUDA_TRIANGLES_WRITEADDR(name,Programs,has_ah,has_ch)             \
  rtc::GeomType *createGeomType_##name(rtc::Device *device)             \
  {                                                                     \
    rtc::SetActiveGPU forDuration(device);                              \
    rtc::Geom::SBTHeader *h;                                            \
    BARNEY_CUDA_CALL(Malloc((void **)&h,sizeof(*h)));                   \
    rtc_cuda_writeAddresses_##name<<<1,32>>>(h);                        \
    device->sync();                                                     \
    rtc::Geom::SBTHeader hh;                                            \
    BARNEY_CUDA_CALL(Memcpy(&hh,h,sizeof(hh),cudaMemcpyDefault));       \
    rtc::TrianglesGeomType *tgt = new rtc::TrianglesGeomType            \
      (device,                                                          \
       sizeof(DD),                                                      \
       hh.ah,                                                           \
       hh.ch);                                                          \
    tgt->resolve = hh.resolve;                                          \
    return tgt;                                                         \
  }
