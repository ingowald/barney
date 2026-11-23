// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/render/OptixGlobals.h"
#include "native/Context.h"
#include "native/GlobalModel.h"
#include "native/ModelSlot.h"
#include "native/render/SamplerRegistry.h"
#include "native/render/MaterialRegistry.h"
#include "native/render/RayQueue.h"
#include "native/FromEnv.h"
#include <chrono>
#if BARNEY_RTC_CUDA
# include "rtcore/cuda/ProgramInterface.h"
# include "native/kernels/W11cRaster.h"
# include "rtcore/cuda/W4bPdl.h"
#endif

namespace BARNEY_NS {
  namespace native {


// #define PROFILE 1
    
    void Context::makeTraceLP(OptixGlobals &dd,
                              ModelSlot *model, Device *device,
                              int generation, bool needHitIDs)
    {
      dd.rays      = device->rayQueue->traceAndShadeReadQueue.rays;
      dd.hitIDs
        = needHitIDs
        ? device->rayQueue->traceAndShadeReadQueue.hitIDs
        : 0;
      dd.numRays   = device->rayQueue->numActive;
      dd.raySplit  = device->rayQueue->traceAndShadeReadQueue.raySplitCap != 0;
      dd.states    = device->rayQueue->traceAndShadeReadQueue.states;
      dd.generation = generation;
      dd.world     = model->world->getDD(device);//,rngSeed);
      dd.accel     = model->getInstanceAccel(device);
      dd.cutPlane  = activeCutPlane;
      // split trace (cuda backend): traverse without shading, then
      // shade only the closest hit. Only valid when no any-hit can
      // reject a hit: opaque materials, no cut plane (which rejects
      // in any-hit/intersect), no volumes. BARNEY_CONFIG=splitTrace=off
      // forces the legacy kernel.
      {
        // a cut plane can reject a hit only if its normal is non-zero
        // (or it is degenerate with w < 0); ANARI's default (0,0,0,0)
        // and barney's (.., -1e30) sentinel never reject anything
        const vec4f &cp = activeCutPlane;
        const bool cutPlaneActive
          =  cp.w > -1e28f
          && (cp.x != 0.f || cp.y != 0.f || cp.z != 0.f || cp.w < 0.f);
        dd.splitTrace
          = FromEnv::explicitlyDisabled("splitTrace")
          ? 0
          : model->splitTraceMode(cutPlaneActive);
        // tensor-core packet kernel (opaque triangles-only worlds) for
        // camera rays: generateRays writes a compact pixel block per
        // warp, so 32 consecutive queue entries are coherent. Later
        // generations interleave shadow and diffuse rays in chunks not
        // aligned to warps; a per-warp packet/SIMT switch there was
        // slower than m3 (and its fallback slowed m6 by 18%).
        if (dd.splitTrace == 3 && generation == 0
            && FromEnv::enabled("tcTrace"))
          dd.splitTrace = 6;
#if BARNEY_RTC_CUDA
        // triangles-only kernel: the wide-BVH one (3) needs every
        // BLAS collapsed to 4-wide; otherwise the binary one (7)
        if (dd.splitTrace == 3 && !model->allBlasWide(device))
          dd.splitTrace = 7;
        // filtering only for the cut plane (opaque materials): the
        // plane test runs inline in the fast kernels instead of the
        // generic filtering kernel m4 -- 9 = wide triangles-only,
        // 12 = user-geometry kernel
        if (dd.splitTrace == 4 && cutPlaneActive
            && !model->needsCoverageFilter()) {
          const int base = model->splitTraceMode(false);
          if (base == 3 && model->allBlasWide(device)) dd.splitTrace = 9;
          else if (base == 1) dd.splitTrace = 12;
        }
        // AMR volumes only (no other user geometry): the volume kernel
        // with the AMR program inlined (16) instead of the all-kinds
        // dispatcher call (m5: 254 regs, 2.2 KB stack)
        if (dd.splitTrace == 5 && model->amrVolumesOnly()
            && !cutPlaneActive && !model->needsCoverageFilter()
            && !FromEnv::explicitlyDisabled("amrKernel"))
          dd.splitTrace = 16;
        // ... with triangles: trace them first in the lean wide kernel
        // (m3, which skips the volume instances), then the volumes
        // only, clipped to the recorded hit (18). In m16 the triangles
        // went through the generic two-level walk under its 32-register
        // cap (NASA sonic surface: 3.3 ms there vs ~1.4 ms in m3)
        if (dd.splitTrace == 16 && model->triangleBlasWide(device)
            && !FromEnv::explicitlyDisabled("amrTriFirst"))
          dd.splitTrace = 18;
        // stochastic coverage in a triangles-only world: lean 4-wide
        // traversal with the triangle filter per candidate (13)
        if (dd.splitTrace == 4 && model->trianglesOnly()
            && model->allBlasWide(device))
          dd.splitTrace = 13;
#endif
        // opaque, unfiltered, volume-free worlds: a shadow ray's first
        // hit decides occlusion (any-hit). Modes 4/5 keep closest-hit
        // (stochastic coverage and volume RNG depend on traversal).
        // mode 4 qualifies when it only filters for the cut plane
        // (deterministic); stochastic coverage needs closest-hit
        dd.shadowAnyHit
          = (dd.splitTrace == 1 || dd.splitTrace == 3
             || dd.splitTrace == 6 || dd.splitTrace == 7
             || dd.splitTrace == 9 || dd.splitTrace == 12
             || (dd.splitTrace == 4 && !model->needsCoverageFilter()))
          && !FromEnv::explicitlyDisabled("shadowAnyHit");
        // w9d: the user-geometry resolve kernel m15 (164 registers,
        // uncapped) fits one 256-thread block per SM (8 warps, latency
        // bound); 128-thread blocks fit three (12 warps): mixed -6%,
        // spheres -4%, tubes -2.3% frame (w9d h1, 2D 256-thread m1).
        // With many user-geometry types the extra warps thrash the
        // instruction cache (zoo: 4 types, m15 +7%, ncu no_instruction
        // 3.6 -> 12.5 per issue), so only up to BARNEY_W9D_R128_MAXTYPES
        // types.
#ifndef BARNEY_W9D_R128_MAXTYPES
# define BARNEY_W9D_R128_MAXTYPES 3
#endif
        // one user-geometry type (mixed, spheres): 32-thread blocks
        // (mixed -0.9% vs 128; tubes, 3 types, +2.6%)
#ifndef BARNEY_W9D_R32_MAXTYPES
# define BARNEY_W9D_R32_MAXTYPES 1
#endif
        {
          static int maxTypes = -1;
          if (maxTypes < 0) {
            const char *e = getenv("W9D_MAXTYPES");
            maxTypes = e ? atoi(e) : BARNEY_W9D_R128_MAXTYPES;
          }
          // m15 runs only after m1/m12; the type count is cached per
          // model slot (ModelSlot::numUserGeomTypes)
          const bool userSplit = dd.splitTrace == 1 || dd.splitTrace == 12;
          const int nt = userSplit ? model->numUserGeomTypes() : 0;
          dd.resolveUserBlock
            = (userSplit && nt <= maxTypes)
            ? (nt <= BARNEY_W9D_R32_MAXTYPES ? 32 : 128) : 0;
        }
#if BARNEY_RTC_CUDA && BARNEY_SHADE_FUSED
        // the shading kernel resolves the hits itself (lean matte
        // triangles only; local single-island trace)
        {
          const int m = dd.splitTrace;
          dd.deferResolve
            = (m == 3 || m == 6 || m == 7 || m == 9 || m == 13)
            && !topo->isDataParallel()
            && model->model->modelSlots.size() == 1
            && model->leanResolveOnly()
            && !FromEnv::explicitlyDisabled("fusedResolve");
        }
#endif
      }

    }

    const OptixGlobals &Context::prepareTraceLP(GlobalModel *model,
                                                Device *device,
                                                int generation,
                                                bool needHitIDs)
    {
      static_assert(sizeof(OptixGlobals) <= sizeof(RayQueue::preparedLP),
                    "launch params larger than the prepared buffer");
      RayQueue *rq = device->rayQueue;
      OptixGlobals dd;
      makeTraceLP(dd,model->modelSlots[0].get(),device,generation,needHitIDs);
      memcpy(rq->preparedLP,(const void*)&dd,sizeof(dd));
      rq->preparedGen  = generation;
      rq->preparedRays = dd.rays;
      return *(const OptixGlobals *)rq->preparedLP;
    }

    int Context::traceLPNumRaysOffset()
    { return (int)offsetof(OptixGlobals,numRays); }
    size_t Context::traceLPSize()
    { return sizeof(OptixGlobals); }

    /*! w11b SPEC: may generation 'gen' (whose launch params are prepared)
        be launched speculatively? Only the wide triangles-only trace (3)
        with the fused shade: that shade checks the true count */
    bool Context::w11bCanSpec(Device *device, int gen)
    {
      RayQueue *rq = device->rayQueue;
      if (rq->preparedGen != gen
          || rq->preparedRays != rq->traceAndShadeReadQueue.rays)
        return false;
      OptixGlobals dd;
      memcpy((void*)&dd,rq->preparedLP,sizeof(dd));
      return dd.splitTrace == 3 && dd.deferResolve && dd.accel != 0;
    }

    bool Context::kernelOnlyFrame() const
    {
#ifndef BARNEY_KONLY
# define BARNEY_KONLY 1
#endif
      return BARNEY_KONLY && BARNEY_RTC_CUDA && canFinalizeEarly();
    }

    void Context::traceRaysLocally(GlobalModel *globalModel,
                                   uint32_t rngSeed,
                                   bool needHitIDs)
    {
      // ------------------------------------------------------------------
      // launch all in parallel ...
      // ------------------------------------------------------------------
      OptixGlobals dd;
      int slotIdx = 0;

#if PROFILE
      typedef  std::chrono::time_point<std::chrono::high_resolution_clock> time_t;
      
      static time_t t_launch[2];
      static time_t t_launched[2];
      static time_t t_sync[2]; 
      static time_t t_synched[2];
      auto t0 = std::chrono::high_resolution_clock::now();
#endif
      
      int which = 0;
      which = -1;
      for (auto model : globalModel->modelSlots) {
        for (auto device : *model->devices) {
          ++which; 
          SetActiveGPU forDuration(device);
          RayQueue *rq = device->rayQueue;
          // launch params already on the device (kernel-only frame): the
          // end-of-shade kernel / prepareTraceLP wrote them, numRays from
          // the count on the device; host copy only for kernel selection
          const bool prepared
            =  rq->preparedGen == currentGeneration
            && rq->preparedRays == rq->traceAndShadeReadQueue.rays;
          rq->preparedGen = -1;
          if (prepared) {
            memcpy((void*)&dd,rq->preparedLP,sizeof(dd));
            dd.numRays = rq->numActive;
          } else
            makeTraceLP(dd,model.get(),device,currentGeneration,needHitIDs);
          device->rayQueue->deferredResolve = false;

          if (FromEnv::logQueues) {
            std::stringstream ss;
            ss << "#bn(" << device->globalRank() << "): ## ray queue kernel TRACE rays " << dd.rays << std::endl;
            ss << "#bn(" << device->globalRank() << "): ## ray queue kernel TRACE hit ids " << dd.hitIDs << " need = " << int(needHitIDs) << std::endl;
            std::cout << ss.str();
          }

          if (dd.numRays == 0 || dd.accel == 0) {
            /* iw - it's perfectly valid for an app to 'render' a model
               that's empty, so it's possible that dd.world is 0. Just
               skip calling the trace kernel, which may not like getting
               called with size 0 */
          } else {
            int bs = 256;
            int nb = divRoundUp(dd.numRays,bs);

#if PROFILE
            t_launch[which] = std::chrono::high_resolution_clock::now();
#endif

#if BARNEY_RTC_CUDA && BARNEY_W11C
            /* w11c: gen-0 primary visibility by ray raster (W11cRaster.h)
               instead of the m3q launch; mode 2 runs both and compares */
            bool w11cDone = false;
#if BARNEY_W4B_PDL
            if (currentGeneration == 0)
              rtc::w4b::state(device->rtc->stream).w11cGen0 = false;
#endif
            const rtc::TraceInterface::HitRecord *w11cMine = 0;
            if (nb && currentGeneration == 0 && w11c::mode()
                && dd.splitTrace == 3 && dd.deferResolve && dd.raySplit
                && BARNEY_RAY_SPLIT >= 2 && BARNEY_W8_SOUPHIT
                && dd.generation == 0) {
              using HR = rtc::TraceInterface::HitRecord;
              HR *hr = 0;
              if (w11c::mode() == 2) {
                static HR *buf = 0; static size_t cap = 0;
                if ((size_t)nb*bs > cap) {
                  if (buf) cudaFree(buf);
                  cap = (size_t)nb*bs; cudaMalloc(&buf,cap*sizeof(HR));
                }
                hr = buf;
              } else
                hr = (HR *)device->rtc->getTraceScratch((size_t)nb*bs*sizeof(HR));
              const bool ok = w11c::run(device->rtc,(const void *)dd.accel,
                                        (const void *)dd.rays,dd.numRays,hr);
              if (ok && w11c::mode() == 2) w11cMine = hr;
              else w11cDone = ok;
#if BARNEY_W4B_PDL
              rtc::w4b::state(device->rtc->stream).w11cGen0 = w11cDone;
              // no m3 launch published chunks: the gen-0 fused shade must
              // not consume a stale count (w11c verify)
              if (w11cDone) rtc::w4b::state(device->rtc->stream).pending = 0;
#endif
            }
            if (w11cDone) {}
            else
#endif
            if (nb && prepared)
              device->traceRays->launchPrepared(vec2i(bs,nb),&dd);
            else if (nb)
              device->traceRays->launch(/* bs,nb intentionally inverted:
                                           always have 1024 in width: */
                                        vec2i(bs,nb),
                                        &dd);
#if BARNEY_RTC_CUDA && BARNEY_W11C
            if (w11cMine)
              w11c::compare(device->rtc,w11cMine,
                            (const rtc::TraceInterface::HitRecord *)
                            device->rtc->getTraceScratch((size_t)nb*bs*sizeof(rtc::TraceInterface::HitRecord)),
                            dd.numRays);
#endif
            if (nb && dd.deferResolve) {
              device->rayQueue->deferredResolve = true;
              device->rayQueue->deferredAccel = (const void *)dd.accel;
              device->rayQueue->deferredHitIDs = dd.hitIDs;
#if BARNEY_W10_DEFER
              device->rayQueue->w10TraceMode = dd.splitTrace;
              device->rayQueue->w10NumInstances
                = (int)model->instances.groups.size();
#endif
            }
#if PROFILE
            t_launched[which] = std::chrono::high_resolution_clock::now();
#endif
          }
        }
        slotIdx++;
      }

      // ------------------------------------------------------------------
      // ... and sync 'til all are done
      // ------------------------------------------------------------------
      which = -1;
      if (globalTraceImpl && !globalTraceImpl->needsSyncAfterLocalTrace())
        return;
      for (auto device : *devices) {
        ++which;
#if PROFILE
        t_sync[which] = std::chrono::high_resolution_clock::now();
#endif
        SetActiveGPU forDuration(device);
        device->rtc->sync();
#if PROFILE
        t_synched[which] = std::chrono::high_resolution_clock::now();
#endif
      }
      if (FromEnv::logQueues) {
        std::stringstream ss;
        ss << "#bn(" << myRank() << "): ## ray queue kernel TRACE DONE" << std::endl;
        std::cout << ss.str();
      }

#if PROFILE
      PRINT(std::chrono::duration_cast<std::chrono::nanoseconds>(t_launch[0]-t0));
      PRINT(std::chrono::duration_cast<std::chrono::nanoseconds>(t_launched[0]-t0));
      PRINT(std::chrono::duration_cast<std::chrono::nanoseconds>(t_launch[1]-t0));
      PRINT(std::chrono::duration_cast<std::chrono::nanoseconds>(t_launched[1]-t0));
      PRINT(std::chrono::duration_cast<std::chrono::nanoseconds>(t_sync[0]-t0));
      PRINT(std::chrono::duration_cast<std::chrono::nanoseconds>(t_synched[0]-t0));
      PRINT(std::chrono::duration_cast<std::chrono::nanoseconds>(t_sync[1]-t0));
      PRINT(std::chrono::duration_cast<std::chrono::nanoseconds>(t_synched[1]-t0));
#endif
    }

  }
} // ::BARNEY_NS

 
