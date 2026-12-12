// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! what a rtc::TextureObject points to. Vulkanite has neither 3D
        images nor textures in compute kernels, so textures are just
        arrays of texels that get filtered in software. MUST match
        TextureDescriptor in rtcore/vulkan/slang/texture.slang.h */
    struct TextureDescriptor {
      uint64_t texels;
      /*! number of texels in each dimension, always at least 1 */
      vec3i    dims;
      /*! one of rtc::DataType */
      int      format;
      /*! one of rtc::AddressMode each */
      int      addressMode[3];
      /*! one of rtc::FilterMode */
      int      filterMode;
      vec4f    borderColor;
      int      normalizedCoords;
      int      isSRGB;
    };

    struct TextureData
    {
      TextureData(Device *device,
                  vec3i dims,
                  rtc::DataType format,
                  const void *texels);
      virtual ~TextureData();

      Texture *createTexture(const rtc::TextureDesc &desc);

      void          *d_texels = 0;
      const vec3i    dims;
      const DataType format;
      Device *const  device;
    };

    struct Texture
    {
      Texture(TextureData *data, const rtc::TextureDesc &desc);
      virtual ~Texture();

      TextureObject getDD() const
      { return (TextureObject)d_descriptor; }

      void          *d_descriptor = 0;
      TextureData   *const data;
      Device        *const device;
    };

  }
}
