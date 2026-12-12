// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


/*! \file native/slang/envMap.slang Slang versions of the kernels in
    native/light/EnvMap.cu that compute the CDFs for importance sampling
    the env map light */

#include "rtcore/vulkan/slang/compute.slang.h"
#include "rtcore/vulkan/slang/texture.slang.h"
#include "native/slang/math.slang.h"

RTC_KERNEL_ARGS(ComputeWeights_xy) {
  float        *allLines_cdf_x;
  TextureObject texture;
  vec2i         textureDims;
};
RTC_KERNEL(ComputeWeights_xy)
{
  RTC_KERNEL_BEGIN(ComputeWeights_xy);
  const int ix = int(ci.getLaunchIndex().x);
  const int iy = int(ci.getLaunchIndex().y);
  if (ix >= args.textureDims.x || iy >= args.textureDims.y) return;

  float weight = 0.f;
  for (int iiy=0;iiy<=2;iiy++)
    for (int iix=0;iix<=2;iix++)
      weight = max(weight,
                   reduce_max(tex2D(args.texture,
                                    (ix+iix*.5f)/(args.textureDims.x),
                                    (iy+iiy*.5f)/(args.textureDims.y)).xyz));
  args.allLines_cdf_x[ix+args.textureDims.x*iy] = weight;
}

RTC_KERNEL_ARGS(ComputeCDFs_doLine) {
  float *cdf_y;
  float *allLines_cdf_x;
  vec2i  textureDims;
};
RTC_KERNEL(ComputeCDFs_doLine)
{
  RTC_KERNEL_BEGIN(ComputeCDFs_doLine);
  const int y = int(ci.getLaunchIndex().x);
  const vec2i dims = args.textureDims;
  if (y >= dims.y) return;
  float *thisLine_pdf = args.allLines_cdf_x + y * dims.x;

  float sum = 0.f;
  for (int ix=0;ix<dims.x;ix++)
    sum += thisLine_pdf[ix];

  if (!(sum > 0.f)) {
    for (int ix=0;ix<dims.x;ix++)
      thisLine_pdf[ix] = float(ix+1)/float(dims.x);
    args.cdf_y[y] = 0.f;
    return;
  }
  const float rcp_sum = 1.f/sum;
  sum = 0.f;
  for (int ix=0;ix<dims.x;ix++) {
    sum += thisLine_pdf[ix];
    thisLine_pdf[ix] = sum * rcp_sum;
  }
  thisLine_pdf[dims.x-1] = 1.f;

  const float theta = ONE_PI * (y+.5f) / dims.y;
  args.cdf_y[y] = sum * sin(theta);
}

RTC_KERNEL_ARGS(Normalize_cdf_y) {
  float *cdf_y;
  float *allLines_cdf_x;
  vec2i  textureDims;
};
RTC_KERNEL(Normalize_cdf_y)
{
  RTC_KERNEL_BEGIN(Normalize_cdf_y);
  if (ci.getThreadIdx().x != 0) return;
  float *cdf_y = args.cdf_y;
  const int N  = args.textureDims.y;

  float sum = 0.f;
  for (int i=0;i<N;i++)
    sum += cdf_y[i];
  if (!(sum > 0.f)) {
    for (int i=0;i<N;i++)
      cdf_y[i] = float(i+1)/float(N);
    return;
  }
  const float rcp_sum = 1.f/sum;
  sum = 0.f;
  for (int i=0;i<N;i++) {
    sum += cdf_y[i];
    cdf_y[i] = sum * rcp_sum;
  }
  cdf_y[N-1] = 1.f;
}
