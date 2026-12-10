// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/sycl/sycl-common.h"
#include "rtcore/sycl/Device.h"
#include "rtcore/sycl/Buffer.h"
#include "rtcore/sycl/Geom.h"
#include "rtcore/sycl/Group.h"
#include "rtcore/sycl/Texture.h"
#include "rtcore/sycl/Denoiser.h"
#include "rtcore/sycl/ComputeInterface.h"

namespace BARNEY_NS {
  namespace rtc {

    inline bool enablePeerAccess(const std::vector<int> &IDs)
    { /* all memory is USM shared memory; nothing to do */ return true; }

  }
}
