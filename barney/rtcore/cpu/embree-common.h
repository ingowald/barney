// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

#include "rtcore/common/rtcore-common.h"
#include "embree4/rtcore.h"

#define __rtc_device /* ignore - for embree device we use all cpu */
#define __rtc_both /* ignore - for embree device we use all cpu */
    
namespace BARNEY_NS {
  namespace rtc {

    // pulls in embree's api namespace, if embree was built with one
    // (EMBREE_API_NAMESPACE); expands to nothing otherwise
    RTC_NAMESPACE_USE
    using namespace owl::common;    
    
    // ------------------------------------------------------------------
    // cuda vector types - we may NOT use the cuda vector types EVEN
    // IF CUDA IS AVAILABLE, because the cuda vector types have
    // alignemnt, and these here do not - meaning that if some files
    // were to get compiled by nvcc and others by gcc/msvc we get
    // nasty differences is interpreting the same types in differnt ways
    // ------------------------------------------------------------------
    struct float3 { float x; float y; float z; };
    struct float4 { float x; float y; float z; float w; };

    inline vec3f load(const BARNEY_NS::rtc::float3 &v) { return (const vec3f&)v; }
    inline vec4f load(const BARNEY_NS::rtc::float4 &v) { return (const vec4f&)v; }
    
  }
}

