// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/sycl/Buffer.h"

namespace BARNEY_NS {
  namespace rtc {

    Buffer::Buffer(Device *device,
                   size_t numBytes,
                   const void *initMem)
      : device(device)
    {
      mem = device->allocMem(numBytes);
      if (initMem)
        device->copy(mem,initMem,numBytes);
    }

    Buffer::~Buffer()
    {
      device->freeMem(mem);
    }

    void Buffer::resize(size_t numBytes)
    {
      device->sync();
      device->freeMem(mem);
      mem = device->allocMem(numBytes);
    }

    void Buffer::upload(const void *hostPtr,
                        size_t numBytes,
                        size_t ofs)
    {
      device->copy(((uint8_t*)mem) + ofs,hostPtr,numBytes);
    }

  }
}
