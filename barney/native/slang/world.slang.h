// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

/*! \file native/slang/world.slang.h Slang equivalent of
    native/light/{Light,EnvMap,DirLight,PointLight,SpotLight,QuadLight}.h,
    and native/render/{DeviceWorld,Renderer}.h. Structs MUST have the
    same memory layout as their C++ counterparts */

#include "native/slang/material.slang.h"

// ------------------------------------------------------------------
// lights
// ------------------------------------------------------------------

/*! Light::Sample */
struct LightSample {
  vec3f direction;
  vec3f radiance;
  float distance;
  float pdf;
  float selectionProbability;
  bool  delta;
  bool  environment;
};

/*! QuadLight::DD */
struct QuadLight {
  vec3f corner;
  vec3f edge0;
  vec3f edge1;
  vec3f emission;
  vec3f normal;
  float area;
};

/*! DirLight::DD */
struct DirLight {
  vec3f direction;
  float radiance;
  vec3f color;
};

/*! PointLight::DD */
struct PointLight {
  vec3f color;
  vec3f position;
  float intensity;
  float power;

  vec3f radianceTowards(vec3f P)
  {
    return isNaN(intensity)
      ? (color * power * ONE_OVER_FOUR_PI)
      : (color * intensity);
  }
};

/*! SpotLight::DD */
struct SpotLight {
  vec3f   color;
  vec3f   position;
  vec3f   axis;
  vec3f   du, dv;
  float   emission;
  float   coneAngle;
  float   softAngle;
  float   innerFrac2;
  float   area;
  uint8_t lambertian;
  uint8_t _pad[3];

  float coneWeight(float cosTheta)
  {
    const float theta = acos(clamp(cosTheta,-1.f,1.f));
    if (!(theta < coneAngle)) return 0.f;
    if (theta <= softAngle) return 1.f;
    const float t = (theta - softAngle) / (coneAngle - softAngle);
    return 1.f - t*t*(3.f - 2.f*t);
  }
};

float cdfGetPDF(int position, float *cdf, int N)
{
  const float f_at_position = cdf[position];
  const float f_before_position = (position != 0) ? cdf[position-1] : 0.f;
  return N*(f_at_position-f_before_position);
}

int sampleCDF(float *cdf, int N, float v, out float pdf)
{
  int begin = 0;
  int end   = N;
  while ((end - begin) > 1) {
    const int mid = (begin+end)/2;
    if (v < cdf[mid-1])
      end = mid;
    else
      begin = mid;
  }
  pdf = cdfGetPDF(begin,cdf,N);
  return begin;
}

/*! point on unit sphere for given latitude/longitude texture coords */
vec3f uvToUnitVector(float f_x, float f_y)
{
  const float phi   = TWO_PI * f_x;
  const float theta = ONE_PI * f_y;
  return vec3f(cos(phi)*sin(theta),sin(phi)*sin(theta),cos(theta));
}

/*! EnvMapLight::DD */
struct EnvMapLight {
  linear3f      toWorld;
  linear3f      toLocal;
  TextureObject texture;
  vec2i         dims;
  float         scale;
  uint8_t       visible;
  float        *cdf_y;
  float        *allCDFs_x;

  bool isValid() { return texture != nullptr; }

  vec2i worldToPixel(vec3f worldDir)
  {
    const vec3f localDir = xfmVector(toLocal,worldDir);
    const float u = sphericalPhi(localDir) * ONE_OVER_TWO_PI;
    const float v = sphericalTheta(localDir) * ONE_OVER_PI;
    return vec2i(int(clamp(u*float(dims.x),0.f,dims.x-1.f)),
                 int(clamp(v*float(dims.y),0.f,dims.y-1.f)));
  }

  float pdf(vec3f dir)
  {
    if (!isValid()) return 0.f;
    const vec2i pixel = worldToPixel(dir);
    const float pdf_y = cdfGetPDF(pixel.y,cdf_y,dims.y);
    const float pdf_x = cdfGetPDF(pixel.x,allCDFs_x+pixel.y*dims.x,dims.x);
    const float theta = sphericalTheta(normalize(xfmVector(toLocal,dir)));
    return pdf_x * pdf_y * 1.f/(TWO_PI*ONE_PI*sin(theta));
  }

  LightSample sample(inout Random r)
  {
    LightSample s = {};
    const float r_y = r.get();
    const float r_x = r.get();
    float pdf_y;
    const int iy = sampleCDF(cdf_y,dims.y,r_y,pdf_y);
    float pdf_x;
    const int ix = sampleCDF(allCDFs_x+dims.x*iy,dims.x,r_x,pdf_x);

    const float sx = (ix+r.get())/dims.x;
    const float sy = (iy+r.get())/dims.y;
    s.radiance    = scale * tex2D(texture,sx,sy).xyz;
    s.direction   = xfmVector(toWorld,uvToUnitVector(sx,sy));
    s.pdf         = pdf_x*pdf_y * 1.f/(TWO_PI*ONE_PI*sin(ONE_PI*sy));
    s.environment = true;
    s.distance    = BARNEY_INF;
    return s;
  }
};

// ------------------------------------------------------------------
// world and renderer
// ------------------------------------------------------------------

/*! DeviceWorld */
struct World {
  int             numQuadLights;
  QuadLight      *quadLights;
  int             numDirLights;
  DirLight       *dirLights;
  int             numPointLights;
  PointLight     *pointLights;
  int             numSpotLights;
  SpotLight      *spotLights;
  int            *instIDToUserInstID;
  float          *instanceOrientations;
  affine3f       *motionDeltas;
  int             numMotionDeltas;
  DeviceMaterial *materials;
  Sampler        *samplers;
  vec4f          *instanceAttributes[5];
  EnvMapLight     envMapLight;
  uint            rank;
  uint            _pad;
};

/*! Renderer::DD */
struct Renderer {
  vec4f         bgColor;
  TextureObject bgTexture;
  uint8_t       bgSpecified;
  float         ambientRadiance;
  int           pathsPerPixel;
  vec4f         cutPlane;
  int           maxVolumeBounces;
  int           volumeMultiScatter;
  int           _pad;
};

/*! OptixGlobals; the launch params for the traceRays() ray gen program */
struct OptixGlobals {
  Ray      *rays;
  HitIDs   *hitIDs;
  int       numRays;
  /*! a rtc::AccelHandle, see trace.slang.h */
  uint64_t  accel;
  World     world;
  vec4f     cutPlane;
};
