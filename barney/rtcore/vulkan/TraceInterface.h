// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! on this backend this exists only as a type that barney's headers
        can refer to; the slang equivalent is in
        rtcore/vulkan/slang/trace.slang.h */
    struct TraceInterface;

  }
}

#define RTC_DECLARE_GLOBALS(ignore) /* ignore */
