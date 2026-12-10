// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/sycl/AppInterface.h"
#include "rtcore/sycl/TraceInterface.h"

/*! tells the barney/native/ and barney/anari/ components that use
    this backend which kind of backend it is */
#define BARNEY_RTC_SYCL 1

/* NanoVDB support is not available on this backend (yet): barney's
   NanoVDB sampler deliberately uses double precision (for overflow
   handling and conservative macrocell ranges), but Intel Arc GPUs have
   no fp64 support. Since all of this backend's kernels have to live in
   a single device image (for device function pointers) any one use of
   fp64 would keep _every_ kernel from running, so turn it off here.
   (the config header was already included, via rtcore-common.h, and
   is #pragma once, so this sticks.) */
#undef BARNEY_HAVE_NANOVDB
#define BARNEY_HAVE_NANOVDB 0
