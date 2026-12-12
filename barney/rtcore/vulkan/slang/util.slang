// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file rtcore/vulkan/slang/util.slang Kernels used by the rtcore
    layer itself, see VulkanContext.cpp */

#include "rtcore/vulkan/slang/compute.slang.h"

RTC_KERNEL_ARGS(rtcCopyWords) { uint *dst; uint *src; uint numWords; };
RTC_KERNEL(rtcCopyWords)
{
  RTC_KERNEL_BEGIN(rtcCopyWords);
  const uint i = ci.getLaunchIndex().x;
  if (i < args.numWords) args.dst[i] = args.src[i];
}

RTC_KERNEL_ARGS(rtcSetWords) { uint *dst; uint numWords; uint value; };
RTC_KERNEL(rtcSetWords)
{
  RTC_KERNEL_BEGIN(rtcSetWords);
  const uint i = ci.getLaunchIndex().x;
  if (i < args.numWords) args.dst[i] = args.value;
}
