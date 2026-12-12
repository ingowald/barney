// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! abstract interface to a denoiser. There is no implementation of
        this for vulkan yet - Device::createDenoiser() always returns
        null - but barney needs the type */
    struct Denoiser {
      Denoiser(Device *device) : device(device) {}
      virtual ~Denoiser() = default;
      virtual void resize(vec2i dims) = 0;
      virtual void run(float blendFactor) = 0;

      vec4f *out_rgba  = 0;
      vec4f *in_rgba   = 0;
      vec3f *in_normal = 0;

      Device *const device;

      bool  upscaleMode = false;
      vec2i outputDims  = {0,0};
    };

  }
}
