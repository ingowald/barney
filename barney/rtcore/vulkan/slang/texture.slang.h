// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

/*! \file rtcore/vulkan/slang/texture.slang.h Software implementation of
    what on other backends is rtc::tex1D/tex2D/tex3D; uses the same
    addressing and filtering rules as CUDA does, but with full float
    precision for the interpolation weights */

#include "rtcore/vulkan/slang/common.slang.h"

/*! MUST match TextureDescriptor in rtcore/vulkan/Texture.h */
struct TextureDescriptor {
  uint64_t texels;
  vec3i    dims;
  int      format;
  /*! an int[3] in C++, but slangc (2026.1.1) crashes with an
      internal error when accessing that */
  vec3i    addressMode;
  int      filterMode;
  vec4f    borderColor;
  int      normalizedCoords;
  int      isSRGB;
};
typedef TextureDescriptor *TextureObject;

/*! MUST match the corresponding enums in
    rtcore/common/rtcore-common.h */
static const int RTC_UCHAR   =  0;
static const int RTC_UCHAR4  =  1;
static const int RTC_FLOAT   = 30;
static const int RTC_FLOAT2  = 31;
static const int RTC_FLOAT3  = 32;
static const int RTC_FLOAT4  = 33;
static const int RTC_USHORT  = 40;
static const int RTC_UCHAR2  = 41;
static const int RTC_USHORT2 = 42;
static const int RTC_HALF    = 50;
static const int RTC_HALF2   = 51;
static const int RTC_HALF3   = 52;
static const int RTC_HALF4   = 53;

static const int RTC_ADDRESS_WRAP   = 0;
static const int RTC_ADDRESS_CLAMP  = 1;
static const int RTC_ADDRESS_BORDER = 2;
static const int RTC_ADDRESS_MIRROR = 3;

static const int RTC_FILTER_POINT   = 0;
static const int RTC_FILTER_LINEAR  = 1;

float rtc_srgbToLinear(float f)
{ return (f <= 0.04045f) ? f/12.92f : pow((f+0.055f)/1.055f,2.4f); }

/*! channels that the texture doesn't have are 0, except for alpha,
    which is 1 */
vec4f rtc_fetchTexel(TextureObject tex, uint64_t idx)
{
  vec4f v = vec4f(0.f,0.f,0.f,1.f);
  switch (tex->format) {
  case RTC_UCHAR: {
    v.x = ((uint8_t *)tex->texels)[idx] / 255.f;
  } break;
  case RTC_UCHAR2: {
    uint8_t *p = (uint8_t *)tex->texels + 2*idx;
    v.xy = vec2f(p[0],p[1]) / 255.f;
  } break;
  case RTC_UCHAR4: {
    const uint bits = ((uint *)tex->texels)[idx];
    v = vec4f(bits & 0xff,(bits >> 8) & 0xff,(bits >> 16) & 0xff,bits >> 24)
      / 255.f;
  } break;
  case RTC_USHORT: {
    v.x = ((uint16_t *)tex->texels)[idx] / 65535.f;
  } break;
  case RTC_USHORT2: {
    uint16_t *p = (uint16_t *)tex->texels + 2*idx;
    v.xy = vec2f(p[0],p[1]) / 65535.f;
  } break;
  case RTC_HALF: {
    v.x = f16tof32(uint(((uint16_t *)tex->texels)[idx]));
  } break;
  case RTC_HALF2: {
    uint16_t *p = (uint16_t *)tex->texels + 2*idx;
    v.xy = vec2f(f16tof32(uint(p[0])),f16tof32(uint(p[1])));
  } break;
  case RTC_HALF3: {
    uint16_t *p = (uint16_t *)tex->texels + 3*idx;
    v.xyz = vec3f(f16tof32(uint(p[0])),f16tof32(uint(p[1])),
                  f16tof32(uint(p[2])));
  } break;
  case RTC_HALF4: {
    uint16_t *p = (uint16_t *)tex->texels + 4*idx;
    v = vec4f(f16tof32(uint(p[0])),f16tof32(uint(p[1])),
              f16tof32(uint(p[2])),f16tof32(uint(p[3])));
  } break;
  case RTC_FLOAT: {
    v.x = ((float *)tex->texels)[idx];
  } break;
  case RTC_FLOAT2: {
    float *p = (float *)tex->texels + 2*idx;
    v.xy = vec2f(p[0],p[1]);
  } break;
  case RTC_FLOAT3: {
    float *p = (float *)tex->texels + 3*idx;
    v.xyz = vec3f(p[0],p[1],p[2]);
  } break;
  case RTC_FLOAT4: {
    float *p = (float *)tex->texels + 4*idx;
    v = vec4f(p[0],p[1],p[2],p[3]);
  } break;
  }
  if (tex->isSRGB != 0)
    v.xyz = vec3f(rtc_srgbToLinear(v.x),
                  rtc_srgbToLinear(v.y),
                  rtc_srgbToLinear(v.z));
  return v;
}

/*! map a texel coordinate to one that lies inside the texture; returns
    -1 if this texel is to use the border color */
int rtc_texelIndex(int i, int N, int addressMode, bool normalizedCoords)
{
  if (i >= 0 && i < N) return i;
  if (addressMode == RTC_ADDRESS_BORDER) return -1;
  if (normalizedCoords) {
    /* mind: in vulkan, the result of '%' is undefined if an operand is
       negative. (-1-i) is how many texels we are to the left of texel
       -1; since 'i' is negative that can't overflow, either */
    if (addressMode == RTC_ADDRESS_WRAP)
      return i >= 0 ? i % N : N-1-((-1-i) % N);
    if (addressMode == RTC_ADDRESS_MIRROR) {
      // texel -1 is the mirror image of texel 0, and so on
      const int m = (i >= 0 ? i : -1-i) % (2*N);
      return m < N ? m : 2*N-1-m;
    }
  }
  return clamp(i,0,N-1);
}

vec4f rtc_getTexel(TextureObject tex, vec3i i)
{
  const bool normalizedCoords = tex->normalizedCoords != 0;
  const vec3i dims = tex->dims;
  const int ix
    = rtc_texelIndex(i.x,dims.x,tex->addressMode.x,normalizedCoords);
  const int iy
    = rtc_texelIndex(i.y,dims.y,tex->addressMode.y,normalizedCoords);
  const int iz
    = rtc_texelIndex(i.z,dims.z,tex->addressMode.z,normalizedCoords);
  if (ix < 0 || iy < 0 || iz < 0) return tex->borderColor;
  return rtc_fetchTexel(tex,uint64_t(ix)
                        +   uint64_t(dims.x)*(uint64_t(iy)
                        +   uint64_t(dims.y)*uint64_t(iz)));
}

/*! largest texel coordinate that we can handle; makes sure that the
    conversion to int is well defined even for coordinates that aren't */
float rtc_texelFloor(float f)
{ return isFinite(f) ? floor(clamp(f,-1e9f,1e9f)) : 0.f; }

vec4f tex3D(TextureObject tex, float x, float y, float z)
{
  vec3f f = vec3f(x,y,z);
  if (tex->normalizedCoords != 0) f = f * vec3f(tex->dims);
  if (tex->filterMode == RTC_FILTER_POINT)
    return rtc_getTexel(tex,vec3i(int(rtc_texelFloor(f.x)),
                                  int(rtc_texelFloor(f.y)),
                                  int(rtc_texelFloor(f.z))));
  f = f - .5f;
  const vec3f f0 = vec3f(rtc_texelFloor(f.x),
                         rtc_texelFloor(f.y),
                         rtc_texelFloor(f.z));
  const vec3f w  = clamp(f - f0,vec3f(0.f),vec3f(1.f));
  const vec3i i  = vec3i(f0);
  vec4f sum = vec4f(0.f);
  for (int iz=0;iz<2;iz++) {
    const float wz = (iz != 0) ? w.z : 1.f-w.z;
    if (wz == 0.f) continue;
    for (int iy=0;iy<2;iy++) {
      const float wyz = wz * ((iy != 0) ? w.y : 1.f-w.y);
      if (wyz == 0.f) continue;
      for (int ix=0;ix<2;ix++) {
        const float wxyz = wyz * ((ix != 0) ? w.x : 1.f-w.x);
        if (wxyz == 0.f) continue;
        sum += wxyz * rtc_getTexel(tex,i+vec3i(ix,iy,iz));
      }
    }
  }
  return sum;
}

vec4f tex2D(TextureObject tex, float x, float y)
{
  vec2f f = vec2f(x,y);
  if (tex->normalizedCoords != 0) f = f * vec2f(tex->dims.xy);
  if (tex->filterMode == RTC_FILTER_POINT)
    return rtc_getTexel(tex,vec3i(int(rtc_texelFloor(f.x)),
                                  int(rtc_texelFloor(f.y)),0));
  f = f - .5f;
  const vec2f f0 = vec2f(rtc_texelFloor(f.x),rtc_texelFloor(f.y));
  const vec2f w  = clamp(f - f0,vec2f(0.f),vec2f(1.f));
  const vec2i i  = vec2i(f0);
  return
    (1.f-w.y) * ((1.f-w.x) * rtc_getTexel(tex,vec3i(i.x,  i.y,  0)) +
                 (    w.x) * rtc_getTexel(tex,vec3i(i.x+1,i.y,  0))) +
    (    w.y) * ((1.f-w.x) * rtc_getTexel(tex,vec3i(i.x,  i.y+1,0)) +
                 (    w.x) * rtc_getTexel(tex,vec3i(i.x+1,i.y+1,0)));
}

vec4f tex1D(TextureObject tex, float x)
{
  float f = x;
  if (tex->normalizedCoords != 0) f = f * float(tex->dims.x);
  if (tex->filterMode == RTC_FILTER_POINT)
    return rtc_getTexel(tex,vec3i(int(rtc_texelFloor(f)),0,0));
  f = f - .5f;
  const float f0 = rtc_texelFloor(f);
  const float w  = clamp(f - f0,0.f,1.f);
  const int   i  = int(f0);
  return
    (1.f-w) * rtc_getTexel(tex,vec3i(i,  0,0)) +
    (    w) * rtc_getTexel(tex,vec3i(i+1,0,0));
}
