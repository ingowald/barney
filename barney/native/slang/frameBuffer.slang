// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


/*! \file native/slang/frameBuffer.slang Slang versions of the kernels in
    native/fb/TiledFB.cu and native/fb/FrameBuffer.cu */

#include "rtcore/vulkan/slang/compute.slang.h"
#include "native/slang/frame.slang.h"
#include "native/slang/material.slang.h"

/*! compute linear pixel index for current thread of a kernel that
    operates on tiles; returns false if this pixel is outside the frame
    buffer */
bool getPixelIndex(ComputeInterface ci, TileDesc *descs, vec2i numPixels,
                   out int idx)
{
  const int subIdx = int(ci.getThreadIdx().x);
  const vec2i lower = descs[ci.getBlockIdx().x].lower;
  const int ix = lower.x + subIdx % tileSize;
  const int iy = lower.y + subIdx / tileSize;
  idx = ix + numPixels.x*iy;
  return ix < numPixels.x && iy < numPixels.y;
}

RTC_KERNEL_ARGS(linearizeColorAndNormalKernel) {
  uint64_t   out_rgba;
  int        colorFormat;
  vec3f     *out_normal;
  float      accumScale;
  TileDesc  *descs;
  AccumTile *tiles;
  vec2i      numPixels;
};
RTC_KERNEL(linearizeColorAndNormalKernel)
{
  RTC_KERNEL_BEGIN(linearizeColorAndNormalKernel);
  int idx;
  if (!getPixelIndex(ci,args.descs,args.numPixels,idx)) return;
  AccumTile *tile = args.tiles + ci.getBlockIdx().x;
  const uint subIdx = ci.getThreadIdx().x;

  // alpha only gets written in the first frame, so doesn't get scaled
  vec4f color = tile->accum[subIdx];
  color.xyz *= args.accumScale;
  if (args.colorFormat == BN_FLOAT32_VEC4)
    ((vec4f *)args.out_rgba)[idx] = color;
  else if (args.colorFormat == BN_UFIXED8_RGBA)
    ((uint *)args.out_rgba)[idx] = make_rgba(color);
  else if (args.colorFormat == BN_UFIXED8_RGBA_SRGB)
    ((uint *)args.out_rgba)[idx] = make_rgba(linear_to_srgb(color));

  if (args.out_normal != nullptr)
    args.out_normal[idx] = tile->normal[subIdx];
}

RTC_KERNEL_ARGS(linearizeMotionTilesKernel) {
  vec2f             *linearOut;
  vec2i              numPixels;
  MotionChannelTile *tiles;
  TileDesc          *descs;
};
RTC_KERNEL(linearizeMotionTilesKernel)
{
  RTC_KERNEL_BEGIN(linearizeMotionTilesKernel);
  int idx;
  if (getPixelIndex(ci,args.descs,args.numPixels,idx))
    args.linearOut[idx]
      = args.tiles[ci.getBlockIdx().x].mv[ci.getThreadIdx().x];
}

RTC_KERNEL_ARGS(linearizeAuxTilesKernel) {
  uint           *linearOut;
  vec2i           numPixels;
  AuxChannelTile *aux;
  TileDesc       *descs;
};
RTC_KERNEL(linearizeAuxTilesKernel)
{
  RTC_KERNEL_BEGIN(linearizeAuxTilesKernel);
  int idx;
  if (getPixelIndex(ci,args.descs,args.numPixels,idx))
    args.linearOut[idx]
      = args.aux[ci.getBlockIdx().x].ui[ci.getThreadIdx().x];
}

RTC_KERNEL_ARGS(setTileCoordsKernel) {
  TileDesc *tileDescs;
  int       numActiveTiles;
  vec2i     numTiles;
  int       globalIndex;
  int       globalIndexStep;
};
RTC_KERNEL(setTileCoordsKernel)
{
  RTC_KERNEL_BEGIN(setTileCoordsKernel);
  const int tid = int(ci.getLaunchIndex().x);
  if (tid >= args.numActiveTiles) return;
  const int tileID = tid * args.globalIndexStep + args.globalIndex;
  args.tileDescs[tid].lower
    = vec2i(tileID % args.numTiles.x,tileID / args.numTiles.x) * tileSize;
}

RTC_KERNEL_ARGS(linearToFixed8) {
  uint   *out_;
  vec4f  *in_;
  vec2i   numPixels;
  uint8_t SRGB;
};
RTC_KERNEL(linearToFixed8)
{
  RTC_KERNEL_BEGIN(linearToFixed8);
  const vec2i pixel = vec2i(ci.getLaunchIndex().xy);
  if (any(pixel >= args.numPixels)) return;
  const int idx = pixel.x + args.numPixels.x*pixel.y;
  vec4f v = saturate(args.in_[idx]);
  if (args.SRGB != 0) v = linear_to_srgb(v);
  args.out_[idx] = make_rgba(v);
}

/*! for a given thread, compute the pixel to read from when scaling an
    image up by a factor of two */
bool getUpscaleInput(ComputeInterface ci, vec2i outSize, vec2i inSize,
                     out int tid, out int inIdx)
{
  tid = int(ci.getLaunchIndex().x);
  const int oy = tid / outSize.x;
  const int ix = min((tid % outSize.x) / 2,inSize.x-1);
  const int iy = min(oy / 2,inSize.y-1);
  inIdx = ix + inSize.x * iy;
  return oy < outSize.y;
}

#define UPSCALE2X_KERNEL(name,T)                                        \
  RTC_KERNEL_ARGS(name) { T *out_; vec2i outSize; T *in_; vec2i inSize; }; \
  RTC_KERNEL(name)                                                      \
  {                                                                     \
    RTC_KERNEL_BEGIN(name);                                             \
    int tid, inIdx;                                                     \
    if (getUpscaleInput(ci,args.outSize,args.inSize,tid,inIdx))         \
      args.out_[tid] = args.in_[inIdx];                                 \
  }

UPSCALE2X_KERNEL(upscale2xUint32Kernel,uint)
UPSCALE2X_KERNEL(upscale2xVec3fKernel,vec3f)
UPSCALE2X_KERNEL(upscale2xVec4fKernel,vec4f)
