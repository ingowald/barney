// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


/*! \file native/slang/shadeRays.slang Slang version of the device code
    in native/kernels/shadeRays.cu; see there for explanations */

#include "rtcore/vulkan/slang/compute.slang.h"
#include "native/slang/frame.slang.h"
#include "native/slang/bounce.slang.h"

vec2f reprojectPoint(float m[16], vec3f p)
{
  const float x = m[0]*p.x + m[4]*p.y + m[ 8]*p.z + m[12];
  const float y = m[1]*p.x + m[5]*p.y + m[ 9]*p.z + m[13];
  const float w = m[3]*p.x + m[7]*p.y + m[11]*p.z + m[15];
  const float invW = w != 0.f ? 1.f/w : 0.f;
  return vec2f(x*invW,y*invW);
}

RTC_KERNEL_ARGS(_shadeRays) {
  World      world;
  Renderer   renderer;
  Camera     camera;
  vec2i      fbSize;
  AccumTile *accumTiles;
  AuxTiles   auxTiles;
  int        accumID;
  RayQueue   rayQueue;
  int        generation;
};

RTC_KERNEL(_shadeRays)
{
  RTC_KERNEL_BEGIN(_shadeRays);
  const int tid = int(ci.getLaunchIndex().x);
  const RayQueue rayQueue = args.rayQueue;
  if (tid >= rayQueue.currentGen.numActive)
    return;
  const int generation = args.generation;
  Ray       ray   = rayQueue.currentGen.rays[tid];
  PathState state = rayQueue.currentGen.states[tid];

  const bool  hadHit    = ray.hadHit();
  const float alpha     = hadHit ? 1.f : state.missAlpha;
  const float incomingZ = ray.tMax;
  const vec3f incomingN = hadHit ? ray.getShadingNormal() : vec3f(0.f);
  const vec3f incomingP = ray.P;

  vec3f fragment = vec3f(0.f);
  Ray shadowRay = {};
  PathState shadowState = {};
  shadowRay.tMax = -1.f;
  bounce(args.world,args.renderer,fragment,
         ray,state,shadowRay,shadowState,generation);

  const bool haveShadowRay = shadowRay.valid();
  const bool haveBounceRay = ray.valid();
  const int  numRaysToWrite = (haveShadowRay?1:0) + (haveBounceRay?1:0);
  if (numRaysToWrite > 0) {
    int writePos = atomicAdd(rayQueue.nextGen.pNumActive,numRaysToWrite);
    if (haveShadowRay) {
      rayQueue.nextGen.rays[writePos]   = shadowRay;
      rayQueue.nextGen.states[writePos] = shadowState;
      ++writePos;
    }
    if (haveBounceRay) {
      rayQueue.nextGen.rays[writePos]   = ray;
      rayQueue.nextGen.states[writePos] = state;
    }
  }

  const int tileID  = state.pixelID / pixelsPerTile;
  const int tileOfs = state.pixelID % pixelsPerTile;
  AccumTile *accumTile = args.accumTiles + tileID;
  if (args.accumID == 0 && generation == 0) {
    // aux channels only get written by the very first ray through each
    // pixel, see DO_AUX_CHANNELS_ONLY_ON_FIRST_FRAME
    accumTile->accum[tileOfs]  = vec4f(fragment,alpha);
    accumTile->normal[tileOfs] = incomingN;
    const HitIDs hitIDs = rayQueue.currentGen.hitIDs[tid];
    const AuxTiles auxTiles = args.auxTiles;
    if (auxTiles.depth != nullptr)
      auxTiles.depth[tileID].ui[tileOfs]  = asuint(hitIDs.depth);
    if (auxTiles.primID != nullptr)
      auxTiles.primID[tileID].ui[tileOfs] = uint(hitIDs.primID);
    if (auxTiles.objID != nullptr)
      auxTiles.objID[tileID].ui[tileOfs]  = uint(hitIDs.objID);
    if (auxTiles.instID != nullptr)
      auxTiles.instID[tileID].ui[tileOfs] = uint(hitIDs.instID);
    if (auxTiles.motion != nullptr && args.camera.haveMotionMatrices != 0
        && incomingZ < 1e19f) {
      const int instID = hitIDs.instID;
      const vec3f prevP
        = (args.world.motionDeltas != nullptr
           && instID >= 0 && instID < args.world.numMotionDeltas)
        ? xfmPoint(args.world.motionDeltas[instID],incomingP)
        : incomingP;
      const vec2f delta = .5f
        * (reprojectPoint(args.camera.currViewProj,incomingP)
           - reprojectPoint(args.camera.prevViewProj,prevP));
      auxTiles.motion[tileID].mv[tileOfs] = delta * vec2f(args.fbSize);
    }
  } else {
    float *out_ = (float *)&accumTile->accum[tileOfs];
    if (fragment.x > 0.f) atomicAdd(out_+0,fragment.x);
    if (fragment.y > 0.f) atomicAdd(out_+1,fragment.y);
    if (fragment.z > 0.f) atomicAdd(out_+2,fragment.z);
  }
}
