// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! file rtcore/sycl/ComputeInterface.h Abstracts device-side compute
  operations (atomics, texture-sampling, etc), defines the interace
  with which compute kernels can talk to the device (to get thread idx
  etc), and the __rtc_launch() mechanism for launching device
  kernels */
#pragma once

#include "rtcore/sycl/Device.h"
#include "rtcore/sycl/Texture.h"

namespace BARNEY_NS {
  namespace rtc {

    // ==================================================================
    // texturing
    // ==================================================================

    /* texturing wrappers; can only be instantiated for 'float' and
       'vec4f' types */
    template<typename T>
    inline T tex1D(rtc::TextureObject to, float x);
    template<typename T>
    inline T tex2D(rtc::TextureObject to, float x, float y);
    template<typename T>
    inline T tex3D(rtc::TextureObject to, float x, float y, float z);

    template<> inline
    float tex1D<float>(rtc::TextureObject to, float x)
    { return ((const TextureSampler *)to)->tex1D(x).x; }
    template<> inline
    vec4f tex1D<vec4f>(rtc::TextureObject to, float x)
    { return ((const TextureSampler *)to)->tex1D(x); }

    template<> inline
    float tex2D<float>(rtc::TextureObject to, float x, float y)
    { return ((const TextureSampler *)to)->tex2D({x,y}).x; }
    template<> inline
    vec4f tex2D<vec4f>(rtc::TextureObject to, float x, float y)
    { return ((const TextureSampler *)to)->tex2D({x,y}); }

    template<> inline
    float tex3D<float>(rtc::TextureObject to, float x, float y, float z)
    { return ((const TextureSampler *)to)->tex3D({x,y,z}).x; }
    template<> inline
    vec4f tex3D<vec4f>(rtc::TextureObject to, float x, float y, float z)
    { return ((const TextureSampler *)to)->tex3D({x,y,z}); }

    // ==================================================================
    // atomics
    // ==================================================================
    template<typename T>
    using atomic_ref_t = sycl::atomic_ref<T,
                                          sycl::memory_order::relaxed,
                                          sycl::memory_scope::device>;

    inline void fatomicMin(float *addr, float value)
    { atomic_ref_t<float>(*addr).fetch_min(value); }

    inline void fatomicMax(float *addr, float value)
    { atomic_ref_t<float>(*addr).fetch_max(value); }

    // ==================================================================
    // compute interface
    // ==================================================================

    /*! note on dimensions: barney uses cuda-style launches where 'x'
        is the fastest-varying dimension; in sycl that is the _last_
        dimension, so we launch with (z,y,x) and swizzle back here */
    struct ComputeInterface {
      ComputeInterface(const sycl::nd_item<3> &item)
        : threadIdx((uint32_t)item.get_local_id(2),
                    (uint32_t)item.get_local_id(1),
                    (uint32_t)item.get_local_id(0)),
          blockIdx((uint32_t)item.get_group(2),
                   (uint32_t)item.get_group(1),
                   (uint32_t)item.get_group(0)),
          blockDim((uint32_t)item.get_local_range(2),
                   (uint32_t)item.get_local_range(1),
                   (uint32_t)item.get_local_range(0)),
          gridDim((uint32_t)item.get_group_range(2),
                  (uint32_t)item.get_group_range(1),
                  (uint32_t)item.get_group_range(0))
      {}

      inline vec3ui getLaunchIndex() const
      { return getThreadIdx() + getBlockIdx() * getBlockDim(); }
      inline vec3ui getThreadIdx() const { return threadIdx; }
      inline vec3ui getBlockDim()  const { return blockDim; }
      inline vec3ui getBlockIdx()  const { return blockIdx; }

      inline int atomicAdd(int *ptr, int inc) const
      { return atomic_ref_t<int>(*ptr).fetch_add(inc); }

      inline float atomicAdd(float *ptr, float inc) const
      { return atomic_ref_t<float>(*ptr).fetch_add(inc); }

      vec3ui threadIdx;
      vec3ui blockIdx;
      vec3ui blockDim;
      vec3ui gridDim;
    };

    struct Dim3Helper : public ::owl::common::vec3ui {
      Dim3Helper(uint32_t ui) : vec3ui(ui,1,1) {}
      Dim3Helper(vec2ui v) : vec3ui(v.x,v.y,1) {}
      Dim3Helper(vec3ui v) : vec3ui(v) {}
    };

    /*! holds a kernel argument as raw bytes. sycl only accepts
        trivially copyable kernel arguments, but many of barney's
        device-data structs are not (owl's vec4f has a user-provided
        copy constructor). Those structs are designed to be copied to
        the device bytewise anyway - that's what a cuda launch does
        with kernel arguments - so we do the same here. */
    template<typename T>
    struct KernelArg {
      KernelArg(const T &t) { memcpy(bytes,&t,sizeof(T)); }
      inline const T &get() const { return *(const T *)bytes; }
      alignas(T) unsigned char bytes[sizeof(T)];
    };

    /*! launches a cuda-style grid of 'nb' blocks of 'bs' threads
        each. 'kernel' is a callable (a lambda generated by
        __rtc_launch) that gets the compute interface plus the
        arguments. Arguments get evaluated here, on the host, and are
        passed to the kernel by value - exactly like a cuda launch */
    template<typename KernelT, typename... Args>
    inline void launchKernel(Device *device,
                             Dim3Helper nb,
                             Dim3Helper bs,
                             KernelT kernel,
                             Args... args)
    {
      if (nb.x == 0 || nb.y == 0 || nb.z == 0) return;
      const sycl::range<3> local(bs.z,bs.y,bs.x);
      const sycl::range<3> global(size_t(nb.z)*bs.z,
                                  size_t(nb.y)*bs.y,
                                  size_t(nb.x)*bs.x);
      auto launchArgs = std::make_tuple(KernelArg<Args>(args)...);
      device->queue.parallel_for
        (sycl::nd_range<3>(global,local),
         [=](sycl::nd_item<3> item) {
           ComputeInterface ci(item);
           std::apply([&](const auto &...a) { kernel(ci,a.get()...); },
                      launchArgs);
         });
    }

  }
}

# define __rtc_global /* nothing */
# define __rtc_launch(myRTC,kernel,nb,bs,...)                           \
  ::BARNEY_NS::rtc::launchKernel                                        \
  ((::BARNEY_NS::rtc::Device *)(myRTC),nb,bs,                           \
   [](::BARNEY_NS::rtc::ComputeInterface &_rtc_ci, auto... _rtc_args)   \
   { kernel(_rtc_ci,_rtc_args...); },                                   \
   __VA_ARGS__)
