// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/sycl/Texture.h"

namespace BARNEY_NS {
  namespace rtc {

    TextureData::TextureData(Device *device,
                             vec3i dims,
                             rtc::DataType format,
                             const void *texels)
      : device(device),
        dims(dims),
        format(format)
    {
      switch (format) {
      case rtc::FLOAT:   sizeOfScalar = 4; numScalarsPerTexel = 1; break;
      case rtc::FLOAT4:  sizeOfScalar = 4; numScalarsPerTexel = 4; break;
      case rtc::UCHAR:   sizeOfScalar = 1; numScalarsPerTexel = 1; break;
      case rtc::UCHAR2:  sizeOfScalar = 1; numScalarsPerTexel = 2; break;
      case rtc::UCHAR4:  sizeOfScalar = 1; numScalarsPerTexel = 4; break;
      case rtc::USHORT:  sizeOfScalar = 2; numScalarsPerTexel = 1; break;
      case rtc::USHORT2: sizeOfScalar = 2; numScalarsPerTexel = 2; break;
      case rtc::HALF:    sizeOfScalar = 2; numScalarsPerTexel = 1; break;
      case rtc::HALF2:   sizeOfScalar = 2; numScalarsPerTexel = 2; break;
      case rtc::HALF3:   sizeOfScalar = 2; numScalarsPerTexel = 3; break;
      case rtc::HALF4:   sizeOfScalar = 2; numScalarsPerTexel = 4; break;
      default:
        throw std::runtime_error("rtc/sycl: texture format not implemented");
      };

      size_t padded_x = (unsigned)dims.x;
      size_t padded_y = std::max(1u,(unsigned)dims.y);
      size_t padded_z = std::max(1u,(unsigned)dims.z);
      size_t numBytes
        = padded_x*padded_y*padded_z*numScalarsPerTexel*sizeOfScalar;
      data = (uint8_t*)device->allocMem(numBytes);
      device->copy(data,texels,numBytes);
    }

    TextureData::~TextureData()
    {
      device->freeMem(data);
    }

    Texture *TextureData::createTexture(const rtc::TextureDesc &desc)
    {
      return new Texture(this,desc);
    }

    Texture::Texture(TextureData *const data,
                     const rtc::TextureDesc &desc)
      : data(data)
    {
      TextureSampler hs;
      hs.texels           = data->data;
      hs.dims             = data->dims;
      hs.format           = data->format;
      hs.filterMode       = desc.filterMode;
      hs.addressMode[0]   = desc.addressMode[0];
      hs.addressMode[1]   = desc.addressMode[1];
      hs.addressMode[2]   = desc.addressMode[2];
      hs.colorSpace       = desc.colorSpace;
      hs.borderColor      = desc.borderColor;
      hs.normalizedCoords = desc.normalizedCoords;
      sampler = (TextureSampler*)data->device->allocMem(sizeof(hs));
      data->device->copy(sampler,&hs,sizeof(hs));
    }

    Texture::~Texture()
    {
      data->device->freeMem(sampler);
    }

  }
}
