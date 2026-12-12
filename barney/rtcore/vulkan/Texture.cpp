// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/vulkan/Texture.h"
#include "rtcore/vulkan/VulkanContext.h"

namespace BARNEY_NS {
  namespace rtc {

    static size_t sizeOfTexel(rtc::DataType format)
    {
      switch (format) {
      case rtc::UCHAR:   return 1;
      case rtc::UCHAR2:  return 2;
      case rtc::UCHAR4:  return 4;
      case rtc::USHORT:  return 2;
      case rtc::USHORT2: return 4;
      case rtc::HALF:    return 2;
      case rtc::HALF2:   return 4;
      case rtc::HALF3:   return 6;
      case rtc::HALF4:   return 8;
      case rtc::FLOAT:   return 4;
      case rtc::FLOAT2:  return 8;
      case rtc::FLOAT3:  return 12;
      case rtc::FLOAT4:  return 16;
      default:
        throw std::runtime_error
          ("#barney.vulkan: unsupported texel format "
           +std::to_string((int)format));
      }
    }

    TextureData::TextureData(Device *device,
                             vec3i dims,
                             rtc::DataType format,
                             const void *texels)
      : device(device),
        dims(dims),
        format(format)
    {
      const size_t numTexels
        = size_t(std::max(dims.x,1))
        * size_t(std::max(dims.y,1))
        * size_t(std::max(dims.z,1));
      d_texels = device->context->alloc(numTexels*sizeOfTexel(format),texels);
    }

    TextureData::~TextureData()
    { device->context->free(d_texels); }

    Texture *TextureData::createTexture(const rtc::TextureDesc &desc)
    { return new Texture(this,desc); }

    Texture::Texture(TextureData *data, const rtc::TextureDesc &desc)
      : data(data), device(data->device)
    {
      TextureDescriptor dd;
      dd.texels           = (uint64_t)data->d_texels;
      dd.dims             = max(data->dims,vec3i(1));
      dd.format           = (int)data->format;
      for (int i=0;i<3;i++)
        dd.addressMode[i] = (int)desc.addressMode[i];
      dd.filterMode       = (int)desc.filterMode;
      dd.borderColor      = desc.borderColor;
      dd.normalizedCoords = desc.normalizedCoords;
      dd.isSRGB           = (desc.colorSpace == COLOR_SPACE_SRGB);
      d_descriptor = device->context->alloc(sizeof(dd),&dd);
    }

    Texture::~Texture()
    { device->context->free(d_descriptor); }

  }
}
