// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/sycl/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! the sycl backend currently has no denoiser
        (Device::createDenoiser() returns null); this only exists so
        the barney sources that refer to the type compile. */
    struct Denoiser {
      Denoiser(Device *device) : rtc(device) {}
      virtual ~Denoiser() = default;
      virtual void resize(vec2i dims) = 0;
      virtual void run(float blendFactor) = 0;

      vec4f *out_rgba  = 0;
      vec4f *in_rgba   = 0;
      vec3f *in_normal = 0;

      Device *const rtc;

      bool upscaleMode = false;
      vec2i outputDims = {0,0};
    };

  }
}
