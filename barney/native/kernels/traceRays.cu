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

namespace BARNEY_NS {
  namespace native {


// #define PROFILE 1
    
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
          auto ctx     = model->ldgContext;
          dd.rays      = device->rayQueue->traceAndShadeReadQueue.rays;
          dd.hitIDs
            = needHitIDs
            ? device->rayQueue->traceAndShadeReadQueue.hitIDs
            : 0;
          dd.numRays   = device->rayQueue->numActive;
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
            // camera rays: generateRays appends a 32-pixel tile row per
            // warp, so 32 consecutive queue entries are coherent. Later
            // generations interleave shadow and diffuse rays in chunks not
            // aligned to warps; a per-warp packet/SIMT switch there was
            // slower than m3 (and its fallback slowed m6 by 18%).
            if (dd.splitTrace == 3 && currentGeneration == 0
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
          }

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

            if (nb)
              device->traceRays->launch(/* bs,nb intentionally inverted:
                                           always have 1024 in width: */
                                        vec2i(bs,nb),
                                        &dd);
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

 
