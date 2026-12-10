// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/sycl/Device.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! device-side texture sampler. Unlike on the cpu backend this
        cannot use virtual functions (not allowed in sycl kernels), so
        it is a plain struct that lives in USM memory and dispatches
        on the texel format. The sampling logic itself follows the cpu
        backend's software sampler. A rtc::TextureObject is a pointer
        to one of these. */
    struct TextureSampler {
      struct LerpAddresses {
        int idx0, idx1;
        float f;
      };

      inline vec4f tex1D(float tc) const;
      inline vec4f tex2D(vec2f tc) const;
      inline vec4f tex3D(vec3f tc) const;

      inline vec4f getTexel(int64_t idx) const;
      inline vec4f applyColorSpace(vec4f v) const;

      static inline float srgbToLinear(float f);
      static inline vec4f lerp_l(float f, vec4f a, vec4f b)
      { return (1.f-f)*a + f*b; }
      static inline float clampf(float f, float lo, float hi)
      { return sycl::fmax(sycl::fmin(f,hi),lo); }
      static inline void computeAddress(LerpAddresses &out,
                                        rtc::AddressMode mode,
                                        float tc, int N);
      static inline void lerpCoords_notNormalized(vec2i &out_coords,
                                                  float &out_f,
                                                  int N,
                                                  float tc);

      const uint8_t   *texels;
      vec3i            dims;
      rtc::DataType    format;
      rtc::FilterMode  filterMode;
      rtc::AddressMode addressMode[3];
      rtc::ColorSpace  colorSpace;
      vec4f            borderColor;
      bool             normalizedCoords;
    };

    struct TextureData
    {
      TextureData(Device *device,
                  vec3i dims,
                  rtc::DataType format,
                  const void *texels);
      ~TextureData();
      Texture *createTexture(const rtc::TextureDesc &desc);

      size_t sizeOfScalar;
      size_t numScalarsPerTexel;
      const vec3i dims;
      const DataType format;
      /*! texels, in USM memory */
      uint8_t *data = 0;
      Device *const device;
    };

    struct Texture
    {
      Texture(TextureData *const data,
              const rtc::TextureDesc &desc);
      ~Texture();
      rtc::TextureObject getDD() const
      { return (rtc::TextureObject)sampler; }

      TextureData    *const data;
      /*! the device-side sampler, in USM memory */
      TextureSampler *sampler = 0;
    };

    // ==================================================================
    // inline implementation of the device-side sampler
    // ==================================================================

    inline float TextureSampler::srgbToLinear(float f)
    {
      return (f <= 0.04045f)
        ? f / 12.92f
        : sycl::pow((f + 0.055f) / 1.055f, 2.4f);
    }

    inline vec4f TextureSampler::applyColorSpace(vec4f v) const
    {
      if (colorSpace == rtc::COLOR_SPACE_SRGB) {
        v.x = srgbToLinear(v.x);
        v.y = srgbToLinear(v.y);
        v.z = srgbToLinear(v.z);
      }
      return v;
    }

    inline vec4f TextureSampler::getTexel(int64_t idx) const
    {
      if (idx < 0) return borderColor;
      switch (format) {
      case rtc::FLOAT4:
        return ((const vec4f*)texels)[idx];
      case rtc::FLOAT:
        return vec4f(((const float*)texels)[idx]);
      case rtc::UCHAR4: {
        vec4uc v = ((const vec4uc*)texels)[idx];
        return applyColorSpace(vec4f(v) * (1.f/255.f));
      }
      case rtc::UCHAR2: {
        vec2uc v = ((const vec2uc*)texels)[idx];
        return applyColorSpace(vec4f(v.x*(1.f/255.f),v.y*(1.f/255.f),0.f,0.f));
      }
      case rtc::UCHAR: {
        uint8_t v = ((const uint8_t*)texels)[idx];
        return applyColorSpace(vec4f(v*(1.f/255.f)));
      }
      case rtc::USHORT: {
        uint16_t v = ((const uint16_t*)texels)[idx];
        return applyColorSpace(vec4f(v*(1.f/65535.f)));
      }
      case rtc::USHORT2: {
        vec2us v = ((const vec2us*)texels)[idx];
        return applyColorSpace(vec4f(v.x*(1.f/65535.f),v.y*(1.f/65535.f),0.f,0.f));
      }
      case rtc::HALF: {
        const uint16_t *h = ((const uint16_t*)texels) + idx;
        return vec4f(halfToFloat(h[0]),0.f,0.f,0.f);
      }
      case rtc::HALF2: {
        const uint16_t *h = ((const uint16_t*)texels) + 2*idx;
        return vec4f(halfToFloat(h[0]),halfToFloat(h[1]),0.f,0.f);
      }
      case rtc::HALF3: {
        const uint16_t *h = ((const uint16_t*)texels) + 3*idx;
        return vec4f(halfToFloat(h[0]),halfToFloat(h[1]),halfToFloat(h[2]),0.f);
      }
      case rtc::HALF4: {
        const uint16_t *h = ((const uint16_t*)texels) + 4*idx;
        return vec4f(halfToFloat(h[0]),halfToFloat(h[1]),
                     halfToFloat(h[2]),halfToFloat(h[3]));
      }
      default:
        return vec4f(0.f);
      }
    }

    inline void TextureSampler::computeAddress(LerpAddresses &out,
                                               rtc::AddressMode mode,
                                               float tc, int N)
    {
      switch (mode) {
      case rtc::WRAP: {
        out = {};
        tc = tc * (float)N - .5f;
        tc = sycl::fmod(tc,(float)N);
        if (tc < 0.f) tc += (float)N;
        float fc = sycl::floor(tc);
        int ic = int(fc);
        out.f = tc - ic;
        out.idx0 = ic;
        out.idx1 = int(sycl::fmod(tc+1.f,(float)N));
      } return;
      case rtc::MIRROR: {
        out = {};
        tc = tc * N + .5f;
        float fc = sycl::floor(tc);
        int ic = int(fc);
        out.f = tc - ic;
        int i0 = ic-1;
        int i1 = ic+0;
        if (i0 < 0) i0 = -i0;
        if (i1 < 0) i1 = -i1;
        i0 = i0 % (2*N);
        i1 = i1 % (2*N);
        if (i0 >= N) i0 = 2*N-1-i0;
        if (i1 >= N) i1 = 2*N-1-i1;
        out.idx0 = i0;
        out.idx1 = i1;
      } return;
      case rtc::BORDER:
        // same as the cpu backend: not implemented, returns border color
        out = {};
        out.idx0 = out.idx1 = -1;
        return;
      case rtc::CLAMP:
      default: {
        tc = tc * N;
        if (tc-.5f <= 0.f) { out.idx0 = out.idx1 = 0; out.f = 0.f; }
        else if (tc-.5f >= N-1) { out.idx0 = out.idx1 = N-1; out.f = 0.f; }
        else {
          out.f = (tc-.5f) - int(tc-.5f);
          out.idx0 = int(tc-.5f);
          out.idx1 = out.idx0+1;
        }
      } return;
      };
    }

    inline void TextureSampler::lerpCoords_notNormalized(vec2i &out_coords,
                                                         float &out_f,
                                                         int N,
                                                         float tc)
    {
      if (tc-.5f <= 0.f) { out_coords = vec2i{ 0, 0 }; out_f = 0.f; return; }
      if (tc-.5f >= N-1) { out_coords = vec2i{ N-1, N-1 }; out_f = 0.f; return; }
      out_f = (tc-.5f) - int(tc-.5f);
      out_coords.x = int(tc-.5f);
      out_coords.y = out_coords.x+1;
    }

    inline vec4f TextureSampler::tex1D(float tc) const
    {
      int size = dims.x;
      int ix = uint32_t(tc * size) % (uint32_t)size;
      return getTexel(ix);
    }

    inline vec4f TextureSampler::tex2D(vec2f tc) const
    {
      if (filterMode == rtc::FILTER_MODE_POINT) {
        int ix = uint32_t(sycl::fabs(tc.x) * dims.x) % (uint32_t)dims.x;
        int iy = uint32_t(sycl::fabs(tc.y) * dims.y) % (uint32_t)dims.y;
        return getTexel(ix+int64_t(iy)*dims.x);
      }
      if (!normalizedCoords)
        return vec4f(0.f);

      LerpAddresses lx,ly;
      computeAddress(lx,addressMode[0],tc.x,dims.x);
      computeAddress(ly,addressMode[1],tc.y,dims.y);

      auto pixelAddress = [](int ix, int iy, int size) -> int64_t {
        return (sycl::min(ix,iy) < 0) ? -1 : (ix+int64_t(iy)*size);
      };
      vec4f v00 = getTexel(pixelAddress(lx.idx0,ly.idx0,dims.x));
      vec4f v01 = getTexel(pixelAddress(lx.idx1,ly.idx0,dims.x));
      vec4f v10 = getTexel(pixelAddress(lx.idx0,ly.idx1,dims.x));
      vec4f v11 = getTexel(pixelAddress(lx.idx1,ly.idx1,dims.x));
      vec4f v0 = lerp_l(lx.f,v00,v01);
      vec4f v1 = lerp_l(lx.f,v10,v11);
      return lerp_l(ly.f,v0,v1);
    }

    inline vec4f TextureSampler::tex3D(vec3f tc) const
    {
      // like the cpu backend, 3D textures only support
      // non-normalized coordinates
      if (normalizedCoords)
        return vec4f(0.f);

      const int Nx = dims.x;
      const int Ny = dims.y;
      const int Nz = dims.z;
      auto pixelAddress = [Nx,Ny](int ix, int iy, int iz) -> int64_t {
        return (sycl::min(ix,sycl::min(iy,iz)) < 0)
          ? int64_t(-1)
          : (ix+int64_t(Nx)*(iy+int64_t(Ny)*iz));
      };

      if (filterMode == rtc::FILTER_MODE_POINT) {
        int lx = (int)clampf(tc.x,0.f,Nx-1.f);
        int ly = (int)clampf(tc.y,0.f,Ny-1.f);
        int lz = (int)clampf(tc.z,0.f,Nz-1.f);
        return getTexel(pixelAddress(lx,ly,lz));
      }

      vec2i lx,ly,lz;
      float fx,fy,fz;
      lerpCoords_notNormalized(lx,fx,Nx,tc.x);
      lerpCoords_notNormalized(ly,fy,Ny,tc.y);
      lerpCoords_notNormalized(lz,fz,Nz,tc.z);

      vec4f v000 = getTexel(pixelAddress(lx.x,ly.x,lz.x));
      vec4f v001 = getTexel(pixelAddress(lx.y,ly.x,lz.x));
      vec4f v010 = getTexel(pixelAddress(lx.x,ly.y,lz.x));
      vec4f v011 = getTexel(pixelAddress(lx.y,ly.y,lz.x));
      vec4f v100 = getTexel(pixelAddress(lx.x,ly.x,lz.y));
      vec4f v101 = getTexel(pixelAddress(lx.y,ly.x,lz.y));
      vec4f v110 = getTexel(pixelAddress(lx.x,ly.y,lz.y));
      vec4f v111 = getTexel(pixelAddress(lx.y,ly.y,lz.y));

      vec4f v00 = lerp_l(fx,v000,v001);
      vec4f v01 = lerp_l(fx,v010,v011);
      vec4f v10 = lerp_l(fx,v100,v101);
      vec4f v11 = lerp_l(fx,v110,v111);
      vec4f v0 = lerp_l(fy,v00,v01);
      vec4f v1 = lerp_l(fy,v10,v11);
      return lerp_l(fz,v0,v1);
    }

  }
}
