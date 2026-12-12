// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/vulkan-common.h"
#include "rtcore/vulkan/AppInterface.h"
#include "rtcore/vulkan/ComputeInterface.h"
#include "rtcore/vulkan/TraceInterface.h"

/*! tells the barney/native/ and barney/anari/ components that use this
    backend which kind of backend it is */
#define BARNEY_RTC_VULKAN 1

inline void rtc_check() {}
