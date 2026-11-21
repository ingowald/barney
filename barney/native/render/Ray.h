// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/common/half.h"
#include "native/packedBSDF/PackedBSDF.h"
#include "native/common/random.h"

namespace BARNEY_NS {
  namespace native {
    /* path state/shade info that does _not_ go over the network */

#define NEW_RNG 1

#ifndef BARNEY_FAST_NORMALIZE
# define BARNEY_FAST_NORMALIZE 1
#endif
/* 160-byte rays moved with 32-byte accesses (cuda backend; round 26) */
#ifndef BARNEY_RAY32
# define BARNEY_RAY32 BARNEY_RTC_CUDA
#endif
    struct PathState {
      // HDR lighting and path weights must not be limited to half range.
      vec3f    throughput;
      int32_t  pixelID;
      float    misWeight;
      int      numDiffuseBounces;
      int      numVolumeBounces;
      /*! pad to 32 bytes: queue entries move as two 16-byte vectors */
      int32_t  pad_ = 0;
    };

    struct RayOnly {
      vec3f    org;
      vec3f    dir;
      float    tMax;
      struct {
        uint32_t isInMedium : 1;
        uint32_t isShadowRay: 1;
        uint32_t dbg        : 1;
        uint32_t crosshair  : 1;
      };
    };

    /*! padded to 112 B so the all-to-all kernels move it as 16-byte vectors */
    struct alignas(16) HitOnly {
      float tHit;
      vec3f       P;
      vec3h       shadingNormal;
      vec3h       geometricNormal;
      uint16_t bsdfType   : 4;
      PackedBSDF::Data hitBSDF;
    };
    
#if RTC_DEVICE_CODE
    inline __rtc_device vec3f normalizeSurfaceNormal(vec3f n)
    {
      // Scaling first avoids float overflow/underflow for valid inverse
      // transforms. Preserve the zero normal that identifies volume hits.
      const float scale = max(fabsf(n.x),max(fabsf(n.y),fabsf(n.z)));
      if (scale == 0.f) return n;
#if BARNEY_FAST_NORMALIZE
      // scale by the power of two of scale's exponent (exact, no division),
      // then multiply by rsqrt: the result is stored as half precision.
      // (three IEEE divisions + 1/sqrt were 10% of the resolve kernel)
      const uint32_t e = min(__float_as_uint(scale) & 0x7f800000u, 0x7e800000u);
      n = n * __uint_as_float(0x7f000000u - e);
      return n * rsqrtf(dot(n,n));
#else
      n = n / scale;
      return normalize(n);
#endif
    }
#endif

    struct Ray {
#if RTC_DEVICE_CODE
      inline __rtc_device void setVolumeHit(vec3f P, float t, vec3f albedo,
                                            float anisotropy,
                                            float scatteringAlbedo);
      inline __rtc_device void setVolumeHitWithEmission(vec3f P, float t,
                                                        vec3f albedo,
                                                        float anisotropy,
                                                        float scatteringAlbedo,
                                                        vec3f emission);
      inline __rtc_device void setVolumeHit(vec3f P, float t, vec3f albedo);
      inline __rtc_device PackedBSDF getBSDF() const;
      inline __rtc_device void setHit(vec3f P, vec3f N, float t,
                                    const PackedBSDF &packedBSDF,
                                    vec3f geometricNormal = vec3f(0.f));
      
      inline __rtc_device bool hadHit() const { return bsdfType != PackedBSDF::NONE; }
      inline __rtc_device void clearHit(float newTMax = BARNEY_INF)
      { bsdfType = PackedBSDF::NONE; tMax = newTMax; }
      
      inline __rtc_device void packNormal(vec3f N);
      inline __rtc_device vec3f unpackNormal() const;
      inline __rtc_device vec3f getShadingNormal() const  { return unpackNormal(); }
      inline __rtc_device vec3f getGeometricNormal() const
      {
        const vec3f n = (vec3f)geometricNormal;
        return dot(n,n) > 0.f ? normalize(n) : n;
      }
#endif

      vec3f   org;
      vec3f   dir;
      float   tMax;
      RNGSeed rngSeed;

      vec3f       P;
      vec3h       shadingNormal;
      vec3h       geometricNormal;
      struct {
        uint16_t bsdfType   : 4;
        uint16_t isInMedium : 1;
        uint16_t isShadowRay: 1;
        uint16_t crosshair  : 1;
        uint16_t _dbg       : 1;
      };
      inline __rtc_device bool dbg() const {
        return _dbg;
      }
      
      union {
        PackedBSDF::Data hitBSDF;
        bn_float4 missColor;
      };
#if BARNEY_RAY32
      /*! pad 144 -> 160 B: every ray is 5 whole 32-byte sectors, moved
          with 32-byte accesses (no partial-sector writes) */
      uint32_t _pad32[4];
#endif
    };
  
#if BARNEY_RAY32
    static_assert(sizeof(Ray) == 160, "BARNEY_RAY32: rays are five 32-byte sectors");
#endif
#ifndef BARNEY_VEC_QUEUE
# define BARNEY_VEC_QUEUE 1
#endif
#if RTC_DEVICE_CODE
    /*! whole-struct queue I/O as 16-byte vectors (Ray = 144 B, PathState
        = 32 B, HitIDs = 16 B; queue arrays are cudaMalloc'ed, so every
        element is 16-byte aligned). Field-by-field copies were dozens of
        4/2-byte loads and stores per ray and saturated the LSU queue. */
    /*! 32-byte accesses through CUDA 13's 32-byte-aligned vector type:
        plain loads/stores the compiler schedules freely (256-bit on
        sm_100, two 128-bit elsewhere). An asm volatile .v8 with a memory
        clobber pinned the generic resolve kernel's memory ops (m2 +36%) */
    __rtc_device __forceinline__ void st32(void *p, const uint4 &a, const uint4 &b)
    {
      ulonglong4_32a v;
      v.x = (unsigned long long)a.x | ((unsigned long long)a.y << 32);
      v.y = (unsigned long long)a.z | ((unsigned long long)a.w << 32);
      v.z = (unsigned long long)b.x | ((unsigned long long)b.y << 32);
      v.w = (unsigned long long)b.z | ((unsigned long long)b.w << 32);
      *(ulonglong4_32a *)__builtin_assume_aligned(p,32) = v;
    }
    __rtc_device __forceinline__ void ld32(const void *p, uint4 &a, uint4 &b)
    {
      const ulonglong4_32a v = *(const ulonglong4_32a *)__builtin_assume_aligned(p,32);
      a = make_uint4((unsigned)v.x,(unsigned)(v.x >> 32),(unsigned)v.y,(unsigned)(v.y >> 32));
      b = make_uint4((unsigned)v.z,(unsigned)(v.z >> 32),(unsigned)v.w,(unsigned)(v.w >> 32));
    }
    template<typename T>
    __rtc_device __forceinline__ void storeVec(T *dst, const T &v)
    {
      static_assert(sizeof(T) % 16 == 0, "storeVec needs a 16-byte multiple");
#if BARNEY_RAY32
      if constexpr (sizeof(T) % 32 == 0) {
        constexpr int N = sizeof(T)/16;
        uint4 tmp[N];
        memcpy(tmp,&v,sizeof(T));
#pragma unroll
        for (int i = 0; i < N; i += 2) st32((uint4 *)dst + i,tmp[i],tmp[i+1]);
        return;
      }
#endif
      constexpr int N = sizeof(T)/16;
      uint4 tmp[N];
      memcpy(tmp,&v,sizeof(T));
      uint4 *d = (uint4 *)__builtin_assume_aligned(dst,16);
#pragma unroll
      for (int i = 0; i < N; i++) d[i] = tmp[i];
    }
    template<typename T>
    __rtc_device __forceinline__ T loadVec(const T *src)
    {
      static_assert(sizeof(T) % 16 == 0, "loadVec needs a 16-byte multiple");
      constexpr int N = sizeof(T)/16;
      uint4 tmp[N];
#if BARNEY_RAY32
      if constexpr (sizeof(T) % 32 == 0) {
#pragma unroll
        for (int i = 0; i < N; i += 2) ld32((const uint4 *)src + i,tmp[i],tmp[i+1]);
        T v;
        memcpy(&v,tmp,sizeof(T));
        return v;
      }
#endif
      const uint4 *s = (const uint4 *)__builtin_assume_aligned(src,16);
#pragma unroll
      for (int i = 0; i < N; i++) tmp[i] = s[i];
      T v;
      memcpy(&v,tmp,sizeof(T));
      return v;
    }
    /*! queue append with one atomic per warp (lane order kept) */
    __rtc_device __forceinline__ int warpAppend(int *counter)
    {
      const unsigned mask = __activemask();
      const int lane = threadIdx.x & 31;
      const int leader = __ffs(mask) - 1;
      int base = 0;
      if (lane == leader) base = atomicAdd(counter,__popc(mask));
      base = __shfl_sync(mask,base,leader);
      return base + __popc(mask & ((1u << lane) - 1));
    }

    inline __rtc_device PackedBSDF Ray::getBSDF() const
    {
      return PackedBSDF((PackedBSDF::Type)bsdfType,hitBSDF);
    }
    
    inline __rtc_device void Ray::setHit(vec3f P, vec3f N, float t,
                                       const PackedBSDF &packedBSDF,
                                       vec3f geometricNormal)
    {
#ifndef BARNEY_VEC_SETHIT
# define BARNEY_VEC_SETHIT 1
#endif
#if BARNEY_RTC_CUDA && BARNEY_VEC_SETHIT
      /* hit fields live in [32, 144): read-modify-write that tail as 7
         16-byte vectors (keeps the flag bits and rngSeed bytes) */
      constexpr size_t B = 32, E = sizeof(Ray);
      if constexpr (offsetof(Ray,P) >= B && E % 16 == 0) {
        constexpr int NV = (E-B)/16;
        uint4 tail[NV];
        const uint4 *src = (const uint4 *)__builtin_assume_aligned((uint8_t *)this + B,16);
#if BARNEY_RAY32
        if constexpr (NV % 2 == 0) {
#pragma unroll
          for (int i = 0; i < NV; i += 2) ld32(src + i,tail[i],tail[i+1]);
        } else
#endif
#pragma unroll
        for (int i = 0; i < NV; i++) tail[i] = src[i];
        Ray r;
        memcpy((uint8_t *)&r + B,tail,E-B);
        r.packNormal(N);
        const vec3f ng = normalizeSurfaceNormal(geometricNormal);
        r.geometricNormal = dot(ng,ng) > 0.f ? ng : normalizeSurfaceNormal(N);
        r.hitBSDF  = packedBSDF.data;
        r.bsdfType = packedBSDF.type;
        r.P        = P;
        memcpy(tail,(uint8_t *)&r + B,E-B);
        uint4 *dst = (uint4 *)__builtin_assume_aligned((uint8_t *)this + B,16);
#if BARNEY_RAY32
        if constexpr (NV % 2 == 0) {
#pragma unroll
          for (int i = 0; i < NV; i += 2) st32(dst + i,tail[i],tail[i+1]);
        } else
#endif
#pragma unroll
        for (int i = 0; i < NV; i++) dst[i] = tail[i];
        this->tMax = t;
        return;
      }
#endif
      this->packNormal(N);
      const vec3f ng = normalizeSurfaceNormal(geometricNormal);
      this->geometricNormal = dot(ng,ng) > 0.f
        ? ng : normalizeSurfaceNormal(N);
      this->hitBSDF   = packedBSDF.data;
      this->bsdfType  = packedBSDF.type;
      this->tMax      = t;
      this->P         = P;
    }
    
    inline __rtc_device
    void Ray::setVolumeHit(vec3f P,
                           float t,
                           vec3f albedo,
                           float anisotropy,
                           float scatteringAlbedo)
    {
      if (this->dbg()) printf("setting volume hit %f %f %f g=%f\n",
                            albedo.x, albedo.y, albedo.z, anisotropy);
      setHit(P, vec3f(0.f), t,
             packedBSDF::HGPhase(albedo, scatteringAlbedo, anisotropy));
    }

    inline __rtc_device
    void Ray::setVolumeHitWithEmission(vec3f P,
                                       float t,
                                       vec3f albedo,
                                       float anisotropy,
                                       float scatteringAlbedo,
                                       vec3f emission)
    {
      packedBSDF::HGPhase phase(albedo, scatteringAlbedo, anisotropy);
      (vec3f&)phase.emission = emission;
      setHit(P, vec3f(0.f), t, phase);
    }

    inline __rtc_device void Ray::setVolumeHit(vec3f P,
                                             float t,
                                             vec3f albedo)
    {
      if (this->dbg()) printf("setting volume hit %f %f %f\n",
                            albedo.x, albedo.y, albedo.z);
      setHit(P, vec3f(0.f), t, packedBSDF::SimplePhase(albedo));
    }

    inline __rtc_device vec3f directLightContribution(vec3f incoming,
                                                      const EvalRes &bsdf,
                                                      vec3f radiance,
                                                      float lightProbability,
                                                      bool environment)
    {
      // Only environment lights have a competing BSDF estimator. Fold the
      // balance weight into the denominator before forming an HDR contribution.
      const float denominator = lightProbability + (environment ? bsdf.pdf : 0.f);
      return incoming * (bsdf.value / denominator) * radiance;
    }

    inline __rtc_device
    void makeShadowRay(Ray &ray,
                       PathState &state,
                       vec3f _tp, vec3f _org, vec3f _dir, float len)
    {
      ray.bsdfType = PackedBSDF::NONE;
      ray.isShadowRay = 1;
      // iw: issue #66: initialize the dbg and crosshair flags; they
      // can still be overwritten but shouldn't be left uninitialized.
      ray._dbg        = 0;
      ray.crosshair   = 0;

      ray.dir = _dir;
      ray.org = _org;
      ray.tMax = len;
      state.throughput = _tp;
      state.misWeight = 1.f;
    }

    inline __rtc_device void Ray::packNormal(vec3f N)
    {
      this->shadingNormal = normalizeSurfaceNormal(N);
    }
  
    inline __rtc_device vec3f Ray::unpackNormal() const
    {
      const vec3f n = (vec3f)shadingNormal;
#if BARNEY_FAST_NORMALIZE
      const float l2 = dot(n,n);
      return l2 > 0.f ? n * rsqrtf(l2) : n;
#else
      return dot(n,n) > 0.f ? normalize(n) : n;
#endif
    }
    
    inline __rtc_device
    bool boxTest(vec3f org, vec3f dir,
                 float &t0, float &t1,
                 const box3f &box)
    {
      vec3f t_lo = (box.lower - org) * rcp(dir);
      vec3f t_hi = (box.upper - org) * rcp(dir);
      vec3f t_nr = min(t_lo,t_hi);
      vec3f t_fr = max(t_lo,t_hi);
      t0 = max(t0,reduce_max(t_nr));
      t1 = min(t1,reduce_min(t_fr));
      return t0 <= t1;
    }

    inline __rtc_device
    bool boxTest(const Ray &ray,
                 range1f &tRange,
                 const box3f &box)
    {
      vec3f org = ray.org;
      vec3f dir = ray.dir;
      return boxTest(org,dir,tRange.lower,tRange.upper,box);
    }

    inline __rtc_device
    bool boxTest(float &t0, float &t1,
                 box3f box,
                 const vec3f org,
                 const vec3f dir)
    {
      vec3f t_lo = (box.lower - org) * rcp(dir);
      vec3f t_hi = (box.upper - org) * rcp(dir);
      vec3f t_nr = min(t_lo,t_hi);
      vec3f t_fr = max(t_lo,t_hi);
      t0 = max(t0,reduce_max(t_nr));
      t1 = min(t1,reduce_min(t_fr));
      return t0 <= t1;
    }

    inline __rtc_device
    bool boxTest(float &t0, float &t1,
                 box4f box,
                 const vec3f org,
                 const vec3f dir)
    {
      return boxTest(t0,t1,box3f({box.lower.x,box.lower.y,box.lower.z},
                                 {box.upper.x,box.upper.y,box.upper.z}),
                     org,dir);
    }
#endif
    
  }  
}
