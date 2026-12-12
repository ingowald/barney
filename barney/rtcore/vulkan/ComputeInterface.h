// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/Device.h"
#include <tuple>
#include <type_traits>

namespace BARNEY_NS {
  namespace rtc {

    /*! on this backend this exists only as a (first) parameter type of
        the '__rtc_global' kernels; the "real" one is in
        rtcore/vulkan/slang/compute.slang.h */
    struct ComputeInterface {};

    struct Dim3Helper : public ::owl::common::vec3ui {
      Dim3Helper(uint32_t ui) : vec3ui(ui,1,1) {}
      Dim3Helper(vec2ui v) : vec3ui(v.x,v.y,1) {}
      Dim3Helper(vec3ui v) : vec3ui(v) {}
    };

    /*! launches the slang kernel of given name. implemented in
        Compute.cpp so we do not have to pull in VulkanContext.h */
    void launchKernel(Device *device,
                      const char *kernelName,
                      vec3ui numBlocks,
                      vec3ui blockSize,
                      const void *args,
                      size_t sizeOfArgs);

    /*! writes kernel arguments into a buffer, with exactly the same
        memory layout as a C struct that has one member for each
        argument. The slang kernels declare this struct through
        RTC_KERNEL_ARGS (see rtcore/vulkan/slang/compute.slang.h) */
    struct ArgsPacker {
      template<typename T>
      inline void add(const T &t)
      {
        static_assert(!std::is_polymorphic<T>::value,
                      "kernel arguments have to be plain data");
        const size_t begin = (bytes.size()+alignof(T)-1) / alignof(T) * alignof(T);
        bytes.resize(begin+sizeof(T));
        memcpy(bytes.data()+begin,&t,sizeof(T));
      }
      std::vector<uint8_t> bytes;
    };

    /*! Params are the parameters the kernel was declared with, Args are
        whatever it got called with; in particular, this makes sure that
        the args get converted to the types that the kernel expects */
    template<typename CI, typename... Params, typename... Args>
    inline void launchKernel(Device *device,
                             const char *kernelName,
                             void (*)(CI,Params...),
                             vec3ui numBlocks,
                             vec3ui blockSize,
                             const Args &...args)
    {
      static_assert(sizeof...(Params) == sizeof...(Args),
                    "wrong number of arguments for kernel launch");
      ArgsPacker packer;
      (packer.add<typename std::decay<Params>::type>(args),...);
      launchKernel(device,kernelName,numBlocks,blockSize,
                   packer.bytes.data(),packer.bytes.size());
    }
  }
}

#define __rtc_global /* device code is in slang */
#define __rtc_launch(myRTC,kernel,nb,bs,...)                            \
  {                                                                     \
    ::BARNEY_NS::rtc::Dim3Helper _nb(nb);                               \
    ::BARNEY_NS::rtc::Dim3Helper _bs(bs);                               \
    ::BARNEY_NS::rtc::launchKernel(myRTC,#kernel,kernel,                \
                                   _nb,_bs,__VA_ARGS__);                \
  }
