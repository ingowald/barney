// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file rtcore/vulkan/vulkan-common.h Common types and macros for the
    vulkan backend.

    Unlike all the other backends, this one does *not* compile any of
    barney's '.cu' kernels for the device: device code is written in
    slang (see rtcore/vulkan/slang and native/slang), and the C++
    compiler only ever sees the host side. Consequently,
    RTC_DEVICE_CODE is never defined here, all device functions are
    plain (unused) host functions, and the bodies of all compute
    kernels are empty - what remains of a '__rtc_global' kernel is its
    signature, which __rtc_launch() uses to marshal the kernel's
    arguments for the slang kernel of same name. */

#include "rtcore/common/rtcore-common.h"

#define __rtc_device /* device code is in slang */
#define __rtc_both   /* device code is in slang */

namespace BARNEY_NS {
  namespace rtc {

    using namespace owl::common;

    // same as on the cpu backend: we must NOT use cuda's vector types
    // even if those are available, because those have 8/16 byte
    // alignment that the slang side does not have
    struct float2 { float x; float y; };
    struct float3 { float x; float y; float z; };
    struct float4 { float x; float y; float z; float w; };
    struct int2 { int x; int y; };
    struct int3 { int x; int y; int z; };
    struct int4 { int x; int y; int z; int w; };

    inline vec3f load(const BARNEY_NS::rtc::float3 &v)
    { return vec3f(v.x,v.y,v.z); }
    inline vec4f load(const BARNEY_NS::rtc::float4 &v)
    { return vec4f(v.x,v.y,v.z,v.w); }
  }
}
