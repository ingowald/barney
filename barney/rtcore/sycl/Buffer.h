// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/sycl/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    struct Buffer
    {
      Buffer(Device *device,
             size_t numBytes,
             const void *initMem);
      virtual ~Buffer();

      void upload(const void *hostPtr,
                  size_t numBytes,
                  size_t ofs = 0);

      void resize(size_t newNumBytes);

      void *getDD() const { return mem; }

      /*! USM memory, see Device::allocMem() */
      void *mem = 0;
      Device *const device;
    };

  }
}
