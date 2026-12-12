// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    struct Buffer {
      Buffer(Device *device,
             size_t numBytes,
             const void *initData);
      virtual ~Buffer();

      void *getDD() const { return d_ptr; }

      /*! same as for all other backends, this does NOT preserve the
          buffer's content */
      void resize(size_t newNumBytes);

      void upload(const void *hostPtr,
                  size_t numBytes,
                  size_t ofs = 0);
      void uploadAsync(const void *hostPtr,
                       size_t numBytes,
                       size_t ofs = 0)
      { upload(hostPtr,numBytes,ofs); }

      Device *const device;
      void   *d_ptr    = 0;
      size_t  numBytes = 0;
    };

  }
}
