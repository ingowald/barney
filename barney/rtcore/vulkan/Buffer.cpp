// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/vulkan/Buffer.h"
#include "rtcore/vulkan/VulkanContext.h"

namespace BARNEY_NS {
  namespace rtc {

    Buffer::Buffer(Device *device,
                   size_t numBytes,
                   const void *initData)
      : device(device),
        d_ptr(device->context->alloc(numBytes,initData)),
        numBytes(numBytes)
    {}

    Buffer::~Buffer()
    { device->context->free(d_ptr); }

    void Buffer::resize(size_t newNumBytes)
    {
      if (newNumBytes == numBytes) return;
      device->context->free(d_ptr);
      d_ptr    = 0;
      numBytes = 0;
      d_ptr    = device->context->alloc(newNumBytes);
      numBytes = newNumBytes;
    }

    void Buffer::upload(const void *hostPtr,
                        size_t numBytes,
                        size_t ofs)
    {
      assert(ofs + numBytes <= this->numBytes);
      device->copy((uint8_t *)d_ptr+ofs,hostPtr,numBytes);
    }

  }
}
