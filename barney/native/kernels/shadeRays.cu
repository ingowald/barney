// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "native/render/Bounce.h"
#include "native/Camera.h"
#include "native/FromEnv.h"
#include "native/GlobalModel.h"
#include "native/fb/FrameBuffer.h"
#include "native/fb/TiledFB.h"
#include "native/render/ShadingInteraction.h"
#include "native/render/RayQueue.h"
#include "native/render/Renderer.h"
#include "native/render/World.h"

namespace BARNEY_NS {
namespace native {

/* register cap (CUDA): 174 regs left it at 11% occupancy, latency-bound.
   3 blocks of 128 (168 regs, 72 B spill): 10 warps/SM instead of 7; with the
   warp-aggregated append below, gen 0/1 shading -16%/-17% (round 19) */
/* 1: one queue-counter atomic per warp (layout as per-thread appends) */
#ifndef BARNEY_SHADE_WARP_APPEND
# define BARNEY_SHADE_WARP_APPEND 1
#endif
#if BARNEY_RTC_CUDA
# ifndef BARNEY_SHADE_MIN_BLOCKS
#  define BARNEY_SHADE_MIN_BLOCKS 3
# endif
# define BARNEY_SHADE_BOUNDS __launch_bounds__(128,BARNEY_SHADE_MIN_BLOCKS)
#else
# define BARNEY_SHADE_BOUNDS
#endif
__rtc_global BARNEY_SHADE_BOUNDS void _shadeRays(const rtc::ComputeInterface &rt,
    World::DD world,
    Renderer::DD renderer,
    Camera::DD camera,
    vec2i fbSize,
    AccumTile *accumTiles,
    AuxTiles auxTiles,
    int accumID,
    SingleQueue readQueue,
    int numRays,
    SingleQueue writeQueue,
    int *d_nextWritePos,
    int generation)
#if !RTC_DEVICE_CODE
    ;
#else
{
  const int tid = rt.getThreadIdx().x + rt.getBlockIdx().x * rt.getBlockDim().x;
#if BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE && BARNEY_SHADE_WARP_APPEND
  // lanes with a ray (before the early exit: all 32 lanes are here)
  const unsigned live = __ballot_sync(0xffffffffu, tid < numRays);
#endif
  if (tid >= numRays)
    return;
#if BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE
  Ray ray = loadVec(readQueue.rays+tid);
  PathState state = loadVec(readQueue.states+tid);
#else
  Ray ray = readQueue.rays[tid];
  PathState state = readQueue.states[tid];
#endif
  const float alpha =
      generation == 0 ? (ray.hadHit() ? 1.f : ray.missColor.w) : 0.f;
  const float incomingZ = ray.tMax;
  const vec3f incomingN = ray.hadHit() ? ray.getShadingNormal() : vec3f(0.f);
  vec3f fragment(0.f);
  Ray shadowRay;
  PathState shadowState;
  shadowRay.tMax = -1.f;
  bounce(world,
      renderer,
      fragment,
      ray,
      state,
      shadowRay,
      shadowState,
      generation);
#ifndef NDEBUG
  if (ray.crosshair && !ray.dbg())
    fragment = vec3f(1.f, 0.f, 0.f);
#endif
#if BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE && BARNEY_SHADE_WARP_APPEND
  {
    // one queue-counter atomic per warp instead of up to two per thread
    // (the per-thread appends serialized on the counter: 27% of the
    // kernel's stall samples). Layout as the per-thread atomics give it:
    // the warp's shadow rays in lane order, then its bounce rays
    const bool hasShadow = shadowRay.tMax > 0.f, hasBounce = ray.tMax > 0.f;
    const unsigned ms = __ballot_sync(live, hasShadow);
    const unsigned mb = __ballot_sync(live, hasBounce);
    const int lane = rt.getThreadIdx().x & 31;
    const unsigned lt = (1u << lane) - 1u;
    const int ns = __popc(ms), nbn = __popc(mb);
    const int leader = __ffs(live) - 1;
    int base = 0;
    if (lane == leader && ns + nbn > 0) base = ::atomicAdd(d_nextWritePos, ns + nbn);
    base = __shfl_sync(live, base, leader);
    if (hasShadow) {
      const int pos = base + __popc(ms & lt);
      storeVec(writeQueue.rays+pos,shadowRay);
      storeVec(writeQueue.states+pos,shadowState);
    }
    if (hasBounce) {
      const int pos = base + ns + __popc(mb & lt);
      storeVec(writeQueue.rays+pos,ray);
      storeVec(writeQueue.states+pos,state);
    }
  }
#elif BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE
  // per-thread atomics keep the queue order the trace kernels were tuned
  // on (warp-aggregated appends regrouped shadow/bounce rays and made the
  // filtering kernel m4 3% slower on mixed+cut)
  if (shadowRay.tMax > 0.f) {
    const int pos = rt.atomicAdd(d_nextWritePos, 1);
    storeVec(writeQueue.rays+pos,shadowRay);
    storeVec(writeQueue.states+pos,shadowState);
  }
  if (ray.tMax > 0.f) {
    const int pos = rt.atomicAdd(d_nextWritePos, 1);
    storeVec(writeQueue.rays+pos,ray);
    storeVec(writeQueue.states+pos,state);
  }
#else
  if (shadowRay.tMax > 0.f) {
    const int pos = rt.atomicAdd(d_nextWritePos, 1);
    writeQueue.rays[pos] = shadowRay;
    writeQueue.states[pos] = shadowState;
  }
  if (ray.tMax > 0.f) {
    const int pos = rt.atomicAdd(d_nextWritePos, 1);
    writeQueue.rays[pos] = ray;
    writeQueue.states[pos] = state;
  }
#endif
  const int tileID = int(state.pixelID / pixelsPerTile);
  const int tileOfs = int(state.pixelID % pixelsPerTile);
  vec4f &out = accumTiles[tileID].accum[tileOfs];
  if (accumID == 0 && generation == 0) {
    out = vec4f(fragment.x, fragment.y, fragment.z, alpha);
    accumTiles[tileID].normal[tileOfs] = incomingN;
    if (auxTiles.depth)
      auxTiles.depth[tileID].f[tileOfs] = incomingZ;
    if (auxTiles.primID)
      auxTiles.primID[tileID].ui[tileOfs] = readQueue.hitIDs[tid].primID;
    if (auxTiles.objID)
      auxTiles.objID[tileID].ui[tileOfs] = readQueue.hitIDs[tid].objID;
    if (auxTiles.instID)
      auxTiles.instID[tileID].ui[tileOfs] = readQueue.hitIDs[tid].instID;
    if (auxTiles.motion && camera.haveMotionMatrices && incomingZ < 1e19f) {
      const int instID = readQueue.hitIDs[tid].instID;
      const vec3f worldHit = ray.P;
      const vec3f prevWorld =
          world.motionDeltas && instID >= 0 && instID < world.numMotionDeltas
          ? xfmPoint(world.motionDeltas[instID], worldHit)
          : worldHit;
      auto reproject = [](const float *m, vec3f p) {
        const float x = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
        const float y = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
        const float w = m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15];
        const float invW = w != 0.f ? 1.f / w : 0.f;
        return vec2f(x * invW, y * invW);
      };
      const vec2f delta = .5f
          * (reproject(camera.currViewProj, worldHit)
              - reproject(camera.prevViewProj, prevWorld));
      auxTiles.motion[tileID].mv[tileOfs] =
          vec2f(delta.x * fbSize.x, delta.y * fbSize.y);
    }
  } else {
    if (generation == 0) {
      if (alpha > 0.f)
        rt.atomicAdd(&out.w, alpha);
      if (auxTiles.depth && incomingZ < auxTiles.depth[tileID].f[tileOfs])
        auxTiles.depth[tileID].f[tileOfs] = incomingZ;
    }
#if BARNEY_RTC_CUDA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    static_assert(sizeof(AccumTile) % 16 == 0 && sizeof(vec4f) == 16,
                  "accum entries must be 16-byte aligned for the vector atomic");
    // one 16-byte vector atomic instead of three scalar ones (same
    // contributions: non-positive and NaN components add nothing)
    if (fragment.x > 0.f || fragment.y > 0.f || fragment.z > 0.f)
      ::atomicAdd((float4 *)&out,
                  make_float4(fragment.x > 0.f ? fragment.x : 0.f,
                              fragment.y > 0.f ? fragment.y : 0.f,
                              fragment.z > 0.f ? fragment.z : 0.f, 0.f));
#else
    if (fragment.x > 0.f)
      rt.atomicAdd(&out.x, fragment.x);
    if (fragment.y > 0.f)
      rt.atomicAdd(&out.y, fragment.y);
    if (fragment.z > 0.f)
      rt.atomicAdd(&out.z, fragment.z);
#endif
  }
}
#endif

void Context::shadeRaysLocally(Renderer *renderer,
    GlobalModel *model,
    Camera *camera,
    FrameBuffer *fb,
    int generation,
    uint32_t rngSeed)
{
  const Camera::DD devCamera = camera->getDD();
  const vec2i fbSize = fb->getNumPixels();
  for (auto slotModel : model->modelSlots) {
    World *world = slotModel->world.get();
    for (auto device : *world->devices) {
      SetActiveGPU forDuration(device);
      RayQueue *rayQueue = device->rayQueue;
      rayQueue->resetWriteQueue();
      const int numRays = rayQueue->numActive;
      if (numRays == 0)
        continue;
      const int bs = 128, nb = divRoundUp(numRays, bs);
      TiledFB *devFB = fb->getFor(device);
      const World::DD devWorld = world->getDD(device);
      const Renderer::DD devRenderer = renderer->getDD(device);
      if (FromEnv::logQueues)
        std::cout << "#bn" << myRank() << ": ## ray queue kernel SHADE "
                  << std::endl
                  << "  from " << rayQueue->traceAndShadeReadQueue.rays << " + "
                  << rayQueue->traceAndShadeReadQueue.states << std::endl
                  << "  to " << rayQueue->receiveAndShadeWriteQueue.rays
                  << " + " << rayQueue->receiveAndShadeWriteQueue.states
                  << std::endl;
      __rtc_launch(device->rtc,
          _shadeRays,
          nb,
          bs,
          devWorld,
          devRenderer,
          devCamera,
          fbSize,
          devFB->accumTiles,
          devFB->auxTiles,
          (int)fb->accumID,
          rayQueue->traceAndShadeReadQueue,
          numRays,
          rayQueue->receiveAndShadeWriteQueue,
          rayQueue->_d_nextWritePos,
          generation);
    }
  }
  for (auto device : *devices) {
    SetActiveGPU forDuration(device);
    device->rtc->sync();
    device->rayQueue->swapAfterShade();
    device->rayQueue->numActive = device->rayQueue->readNumActive();
  }
}
} // namespace native
} // namespace BARNEY_NS
