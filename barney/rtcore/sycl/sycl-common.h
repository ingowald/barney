// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file rtcore/sycl/sycl-common.h common includes and definitions for
    the 'sycl' rtcore backend. This backend runs all barney kernels as
    SYCL kernels on a (Intel) GPU, and uses embree's SYCL/GPU support
    (i.e., hardware ray tracing on Intel Xe GPUs) for traversal. */

#pragma once

// sycl _has_ to come before embree, so embree enables its sycl API
#include <sycl/sycl.hpp>

/* owl::common pulls in sin and cos via 'using ::cos'. If only
   <cmath> was included, that is only the *double* version, so owl's
   vector functors (e.g. cos(vec3f)) would compute in double
   precision. Many GPUs (e.g. Intel Arc) have no fp64 support at all,
   and sycl refuses to run any kernel that uses it. The C++ <math.h>
   also puts the float overloads into the global namespace, so
   including it before owl makes owl pick those up. */
#include <math.h>

#include "rtcore/common/rtcore-common.h"
#include "embree4/rtcore.h"

#if !defined(EMBREE_SYCL_SUPPORT)
# error "rtcore/sycl requires an embree that was built with EMBREE_SYCL_SUPPORT"
#endif

/* in sycl everything is single-source; the compiler figures out on
   its own which functions get called from kernels */
#define __rtc_device /* ignore */
#define __rtc_both   /* ignore */

/* sycl device code cannot call variadic functions; barney's device
   code only uses printf for (normally disabled) debug output, so
   compile it out in the device pass. Host code keeps the real
   printf. (<cstdio> has already been included via sycl.hpp, so this
   does not affect its declarations.) */
#if defined(__SYCL_DEVICE_ONLY__)
# include <cstdio>
# define printf(...) ((void)0)
#endif

/* like on the cpu backend, the barney sources should always see the
   'device' code paths, because the same source gets compiled for both
   host and device */
#ifndef RTC_DEVICE_CODE
# define RTC_DEVICE_CODE 1
#endif

namespace BARNEY_NS {
  namespace rtc {

    // pulls in embree's api namespace, if it has one
    RTC_NAMESPACE_USE
    using namespace owl::common;

    // ------------------------------------------------------------------
    // same non-aligned vector types as the cpu backend uses
    // ------------------------------------------------------------------
    struct float3 { float x; float y; float z; };
    struct float4 { float x; float y; float z; float w; };

    inline vec3f load(const BARNEY_NS::rtc::float3 &v) { return (const vec3f&)v; }
    inline vec4f load(const BARNEY_NS::rtc::float4 &v) { return (const vec4f&)v; }

    /*! returns the device-side address of a function that is marked
        as RTC_SYCL_INDIRECTLY_CALLABLE, so it can be stored in device
        memory and called from inside a kernel. Note this requires
        all kernels to live in the same device image (see
        -fsycl-device-code-split=off in rtcore/sycl/CMakeLists.txt) */
    template<auto F>
    inline decltype(F) getDeviceFunctionPointer(sycl::queue &queue)
    {
      uint64_t *d_fptr = sycl::malloc_shared<uint64_t>(1,queue);
      queue.single_task([=]() {
        *d_fptr = reinterpret_cast<uint64_t>(F);
      }).wait_and_throw();
      uint64_t fptr = *d_fptr;
      sycl::free(d_fptr,queue);
      return reinterpret_cast<decltype(F)>(fptr);
    }

  }
}
