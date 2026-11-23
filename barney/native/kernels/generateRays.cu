// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifdef __CUDACC__
# define OWL_DISABLE_TBB
#endif
#include "native/common/barney-common.h"
#include "native/DeviceGroup.h"
#include "native/render/Ray.h"
#include "native/render/RayQueue.h"
#include "native/Camera.h"
#include "native/ImageRegion.h"
#include "native/render/Renderer.h"
#include "native/fb/FrameBuffer.h"
#include "native/FromEnv.h"
#include "native/render/OptixGlobals.h"
#include "native/GlobalModel.h"
#include "native/ModelSlot.h"
#include "native/render/CameraRay.h"
#if BARNEY_RTC_CUDA
# include "rtcore/cuda/W11cWorld.h"
#endif

/* 1: fixed queue slots (launch slot * 1024 + warp * 32 + lane) instead
   of a per-warp atomic append, 4 blocks of 256 threads per tile (several
   blocks per SM), and the 144-B rays written through shared memory as
   full, coalesced 16-B chunks: every 32-B sector that holds a live ray
   byte is written completely (no L2 partial-sector fills), the two
   sectors per ray pair that hold only hit data are skipped. HitIDs only
   when the frame buffer needs them. Queue order: tile launch order, one
   compact pixel block per warp (BARNEY_GEN_WARP_SHAPE). */
#ifndef BARNEY_GEN_FIXED
# define BARNEY_GEN_FIXED 1
#endif
#if !BARNEY_RTC_CUDA || !BARNEY_VEC_QUEUE
# undef BARNEY_GEN_FIXED
# define BARNEY_GEN_FIXED 0
#endif

namespace BARNEY_NS {
  namespace native {
    /*! threads per block of _generateRays */
    enum { GEN_BLOCK = BARNEY_GEN_FIXED ? 256 : pixelsPerTile };
    /*! generates a new wave-front of rays, to be written to
      'rayQueue[]', at (atomically incrementable) positoin
      *d_count. This kernel operates on *tiles* (not complete frames);
      the list of tiles to generate rays for is passed in 'tileDescs';
      there will be one cuda block per tile */

    __rtc_global
    void _generateRays(const rtc::ComputeInterface &rt,
                       Camera::DD camera,
                       Renderer::DD renderer,
                       /*! a unique random number seed value for pixel
                         and lens jitter; probably just accumID */
                       int accumID,
                       /*! full frame buffer size, to check if a given
                         tile's pixel ID is still valid */
                       vec2i fbSize,
                       /*! pointer to a device-side int that tracks the
                         next write position in the 'write' ray
                         queue; can be atomically incremented on the
                         device */
                       int *d_count,
                       /*! pointer to device-side ray queue to write
                         newly generated raysinto */
                       SingleQueue rayQueue,
                       /*! tile descriptors for the tiles that the
                         frame buffer owns on this device; rays
                         should only get generated for these tiles */
                       TileDesc *tileDescs,
                       bool enablePerRayDebug,
                       /*! block -> tile slot (Morton order); may be null */
                       const int *tileLaunchOrder,
                       /*! write the HitIDs (only read when the frame
                           buffer has ID/motion channels) */
                       bool writeHitIDs,
                       /*! kernel-only frame: gen-0 trace launch params,
                           written to d_lp by block 0 (null: none) */
                       uint4 *d_lp,
                       TraceLPBlob lp,
                       int lpChunks
                       )
#if !RTC_DEVICE_CODE
    ;
#else
    {
#if BARNEY_RTC_CUDA && defined(__CUDA_ARCH__) && defined(BARNEY_W11B_GPDL) && BARNEY_W11B_GPDL
      /* w11b GPDL (off by default: 4.2M +0.3%, 125M +0.8%): the gen-0 trace (m3 / m3q, launched as a programmatic
         dependent) may become resident now; it waits for this grid's
         completion (griddepcontrol.wait) before reading anything */
      asm volatile("griddepcontrol.launch_dependents;");
#endif
      // ------------------------------------------------------------------
      if (d_lp && rt.getBlockIdx().x == 0 && rt.getThreadIdx().x < lpChunks)
        d_lp[rt.getThreadIdx().x]
          = ((const uint4 *)lp.w)[rt.getThreadIdx().x];
#if BARNEY_GEN_FIXED
      // 4 blocks of 256 threads per tile
      const int tileSlot = rt.getBlockIdx().x >> 2;
      int tileID   = tileLaunchOrder
        ? tileLaunchOrder[tileSlot]
        : tileSlot;
      int lPixelID = (rt.getBlockIdx().x & 3) * GEN_BLOCK + rt.getThreadIdx().x;
#else
      int tileID   = tileLaunchOrder
        ? tileLaunchOrder[rt.getBlockIdx().x]
        : rt.getBlockIdx().x;
      int lPixelID = rt.getThreadIdx().x;
#endif

      // if (tileID == 0 && lPixelID == 0)
      //   printf("pixel 0/0, accum %i\n",accumID);

      // Each warp of the tile covers an 8x4 pixel block (instead of a
      // 32x1 row): rays are appended per warp, so 32 consecutive queue
      // entries are a compact screen-space block -- coherent packets for
      // the tensor-core trace kernel and less divergence elsewhere.
      // Pixels, seeds and pixelIDs are unchanged; only queue order is.
      static_assert(tileSize == 32, "8x4 warp blocks assume 32x32 tiles");
      const int warpInTile = lPixelID / 32, laneInWarp = lPixelID % 32;
      int lx, ly;
      genSlotPixel(lPixelID,lx,ly);
      vec2i tileOffset = tileDescs[tileID].lower;
      int ix = lx + tileOffset.x;
      int iy = ly + tileOffset.y;

      Ray ray;
      PathState state;
      state.pixelID = tileID * (tileSize*tileSize) + ly*tileSize + lx;
      makeCameraRay<BARNEY_GEN_FIXED>(camera,renderer.cutPlane,&renderer,
                                      accumID,fbSize,ix,iy,ray,state);
#ifdef NDEBUG
      // debug prints and crosshairs always off
#else
      if (enablePerRayDebug) {
        int dbg_target_x = fbSize.x/2;
        int dbg_target_y = fbSize.y/2;

        bool crossHair_x = (ix == dbg_target_x);
        bool crossHair_y = (iy == dbg_target_y);

        ray._dbg
          = (crossHair_x && crossHair_y);
        ray.crosshair
          = (crossHair_x || crossHair_y);
      }
#endif
      if (1 && ray.dbg())
        printf("======================\nspawned %f %f %f dir %f %f %f\n",
               ray.org.x,
               ray.org.y,
               ray.org.z,
               (float)ray.dir.x,
               (float)ray.dir.y,
               (float)ray.dir.z);
#if BARNEY_GEN_FIXED
      {
        static_assert(sizeof(Ray) == (BARNEY_RAY32 ? 160 : 144)
                      && sizeof(PathState) == 32,
                      "chunk layout assumes 144-B (RAY32: 160-B) rays, 32-B states");
        /* stage rows of 9 chunks: the 144-B rays below, or the split
           hot records (RAY_HOT_CHUNKS <= 9 per ray) */
        constexpr int RC = 9;
        __shared__ uint4 stage[GEN_BLOCK/32][RC*32];
        const int lane = laneInWarp;
        uint4 *wb = stage[threadIdx.x >> 5];
        const int warpBase = tileSlot * pixelsPerTile + warpInTile * 32;
#if BARNEY_RAY_SPLIT
        if (rayQueue.raySplitCap) {
          /* split layout (Ray.h): the warp's 32 hot records are one
             contiguous block, stored as consecutive 16-B chunks
             through the stage (chunk c of ray r at c*32 + (r ^ c*SW):
             conflict-free both ways); the miss color goes to its own
             array */
          constexpr int CH = RAY_HOT_CHUNKS, SW = 8/CH;
          uint4 h[CH];
          rayToHot(ray,h);
#pragma unroll
          for (int i = 0; i < CH; i++)
            wb[i*32 + (lane ^ (i*SW))] = h[i];
          __syncwarp();
          uint4 *dst = rayHotPtr(rayQueue.rays,warpBase);
#pragma unroll
          for (int k = 0; k < CH; k++) {
            const int idx = k*32 + lane;
            const int r = idx / CH, c = idx % CH;
            dst[idx] = wb[c*32 + (r ^ (c*SW))];
          }
#if BARNEY_RAY_SPLIT >= 2
          memcpy(&state.splitRng,&ray.rngSeed,sizeof(state.splitRng));
#endif
#if !(BARNEY_SHADE_CAMVIRT && BARNEY_RAY_SPLIT >= 2)
          /* (CAMVIRT: gen-0 shading recomputes the state and the miss
             color from the slot, CameraRay.h) */
          float4 mc;
          memcpy(&mc,&ray.missColor,sizeof(mc));
          rayMissColors(rayQueue.rays,rayQueue.raySplitCap)[warpBase + lane] = mc;
          storeVec(rayQueue.states + warpBase + lane,state);
#else
          /* p6: except the seed, when m13's filter advances it in the
             state (the shade then reads it back) */
          if (rayQueue.splitRngLive)
            storeVec(rayQueue.states + warpBase + lane,state);
#endif
          if (writeHitIDs)
            storeVec(rayQueue.hitIDs + warpBase + lane,
                     HitIDs{BARNEY_INF,-1,-1,-1});
          return;
        }
#endif
#if BARNEY_RAY32
        {
          /* RAY32 (up_m6): rays are 160 B = five whole 32-B sectors, so a
             lane's own 32-B stores never write a partial sector and the
             stage is not needed. Only the live sectors [0,96): org, dir,
             tMax | rngSeed, P, normals | flags, missColor; [96,160) holds
             only hit data (written by the resolve), as the 144-B path
             below skips it */
          uint4 tmp[6];
          memcpy(tmp,&ray,sizeof(tmp));
          uint4 *dst = (uint4 *)(rayQueue.rays + warpBase + lane);
#pragma unroll
          for (int i = 0; i < 6; i += 2) st32(dst + i,tmp[i],tmp[i+1]);
        }
#else
        uint4 tmp[RC];
        memcpy(tmp,&ray,sizeof(Ray));
        // lane-major staging: (lane*9+i) mod 8 differs across the 8 lanes
        // of a 128-B phase, so no bank conflicts
#pragma unroll
        for (int i = 0; i < RC; i++) wb[lane*RC+i] = tmp[i];
        __syncwarp();
        uint4 *dst = (uint4 *)(rayQueue.rays + warpBase);
#pragma unroll
        for (int k = 0; k < RC; k++) {
          const int idx = k*32 + lane;
          const int r = idx / RC, c = idx - r*RC;
          // ray pair = 9 sectors; [96,128) of the even ray and [112,144)
          // of the odd ray hold only hit data (written by the resolve)
          const bool dead = (r & 1) ? (c >= 7) : (c == 6 || c == 7);
          if (!dead) dst[idx] = wb[idx];
        }
#endif
        storeVec(rayQueue.states + warpBase + lane,state);
        if (writeHitIDs)
          storeVec(rayQueue.hitIDs + warpBase + lane,
                   HitIDs{BARNEY_INF,-1,-1,-1});
      }
#elif BARNEY_RTC_CUDA && BARNEY_VEC_QUEUE
      const int pos = warpAppend(d_count);
      storeVec(rayQueue.rays+pos,ray);
      storeVec(rayQueue.states+pos,state);
      storeVec(rayQueue.hitIDs+pos,HitIDs{BARNEY_INF,-1,-1,-1});
#else
      int pos = rt.atomicAdd(d_count,1);

      rayQueue.rays[pos] = ray;
      rayQueue.states[pos] = state;
      rayQueue.hitIDs[pos] = {BARNEY_INF,-1,-1,-1};
#endif
    }
#endif
  
    void Context::generateRays(Camera *camera,
                               Renderer *renderer,
                               FrameBuffer *fb,
                               GlobalModel *model)
    {
      const bool konly = model && kernelOnlyFrame();
      auto getPerRayDebug = [&]()
      {
        const char *fromEnv = getenv("BARNEY_DBG_RENDER");
        return fromEnv && std::stoi(fromEnv);
      };
      static bool enablePerRayDebug = getPerRayDebug();
      
      assert(fb);
      int accumID=fb->accumID;
      // ------------------------------------------------------------------
      // launch all GPUs to do their stuff
      // ------------------------------------------------------------------
      Camera::DD cameraDD = camera->getDD();
      for (auto device : *devices) {
        SetActiveGPU forDuration(device);
        TiledFB *devFB = fb->getFor(device);
        RayQueue *rq = device->rayQueue;
#if BARNEY_W10_DEFER
        // (normally already restored by the gen-2 shade)
        rq->w10ClearReadOfs();
        rq->w10Phase = 0;
#endif
#if !BARNEY_GEN_FIXED
        // fixed slots need no counter; shading resets it before use
        rq->resetWriteQueue();
        rq->counterIsZero = false;
#endif
        // every thread of every launched tile appends exactly one ray, so
        // the count is known on the host: no sync, no readback (the trace
        // launch queues behind generateRays on the stream)
#if BARNEY_RAY_SPLIT && BARNEY_GEN_FIXED && BARNEY_SHADE_FUSED
        /* split queue layout (Ray.h) only when every generation of this
           frame traces with a split kernel and shades with the fused
           resolve+shade kernel (the only readers that know the layout):
           the gen-0 trace params decide it (later generations differ
           only in modes 3 <-> 6, both fused) */
        {
          bool split = false;
          static const bool noSplit = FromEnv::explicitlyDisabled("raySplit");
          OptixGlobals dd;
          if (model && devices->size() == 1 && !noSplit) {
            makeTraceLP(dd,model->modelSlots[0].get(),device,0,
                        fb->needHitIDs());
            split = dd.deferResolve && dd.accel != 0;
          }
          const int cap = split ? rq->size : 0;
          rq->receiveAndShadeWriteQueue.raySplitCap = cap;
          rq->traceAndShadeReadQueue.raySplitCap = cap;
          /* p6: m13's coverage filter reads and advances the rngSeed,
             which split layout 2 keeps in PathState::splitRng (all
             generations trace with m13 then: same world) */
          const int rngLive = split && dd.splitTrace == 13 ? 1 : 0;
          rq->receiveAndShadeWriteQueue.splitRngLive = rngLive;
          rq->traceAndShadeReadQueue.splitRngLive = rngLive;
        }
#endif
        const SingleQueue target = rq->receiveAndShadeWriteQueue;
        rq->swapAfterGeneration();
        rq->numActive = devFB->numActiveTilesThisGPU*pixelsPerTile;
        if (FromEnv::logQueues)
          printf("#bn: ## ray queue generated %i\n",rq->numActive);
        // gen-0 trace launch params: written by generateRays' block 0
        TraceLPBlob lpBlob{};
        uint4 *d_lp = nullptr;
        if (konly) {
          prepareTraceLP(model,device,0,fb->needHitIDs());
          memcpy(&lpBlob,rq->preparedLP,sizeof(lpBlob));
          d_lp = (uint4 *)device->traceRays->d_lpData;
        }

        if (FromEnv::logQueues) {
          std::stringstream ss;
          ss  << "#bn(" << myRank() << "): ## ray queue op GENERATE "
              << target.rays
              << " + " << target.states
              << std::endl;
          std::cout << ss.str();
        }
        
#if BARNEY_RTC_CUDA && BARNEY_W11C
        {
          /* w11c: the camera wave for the gen-0 ray raster (traceRays.cu).
             Pinhole perspective, fixed queue slots, one device, every
             tile of the frame on it */
          rtc::w11c::Frame &f = rtc::w11c::frame(device->rtc);
          const vec2i nt = divRoundUp(fb->renderPixels,vec2i(tileSize));
          f.valid = BARNEY_GEN_FIXED && BARNEY_GEN_WARP_SHAPE == 1
            && devices->size() == 1
            && cameraDD.type == Camera::PERSPECTIVE
            && !(cameraDD.perspective.apertureRadius > 0.f)
            && devFB->numActiveTilesThisGPU == nt.x*nt.y;
          const auto &p = cameraDD.perspective;
          for (int k=0;k<3;k++) {
            f.lens[k]  = (&p.lens_00.x)[k];
            f.dir00[k] = (&p.dir_00.x)[k];
            f.du[k]    = (&p.dir_du.x)[k];
            f.dv[k]    = (&p.dir_dv.x)[k];
          }
          for (int k=0;k<4;k++) f.region[k] = (&cameraDD.imageRegion.x)[k];
          f.fbW = fb->renderPixels.x; f.fbH = fb->renderPixels.y;
          f.tileDescs = (const int2 *)devFB->tileDescs;
          f.tileLaunchOrder = devFB->tileLaunchOrder;
          f.numTiles = devFB->numActiveTilesThisGPU;
        }
#endif
        __rtc_launch(//device
                     device->rtc,
                     //kernel
                     _generateRays,
                     // launch config
                     devFB->numActiveTilesThisGPU*(pixelsPerTile/GEN_BLOCK),
                     GEN_BLOCK,
                     // args
                     cameraDD,
                     renderer->getDD(device),
                     accumID,
                     fb->renderPixels,
                     rq->_d_nextWritePos,
                     target,
                     devFB->tileDescs,
                     enablePerRayDebug,
                     devFB->tileLaunchOrder,
                     fb->needHitIDs(),
                     d_lp,
                     lpBlob,
                     (int)divRoundUp(traceLPSize(),(size_t)16)
                     );
      }
    }


  }
}
