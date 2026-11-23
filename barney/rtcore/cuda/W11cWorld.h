// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! w11c: per-world registry for the gen-0 "ray raster" path
    (native/kernels/W11cRaster.h). Set by InstanceGroup::buildAccel for
    worlds that are exactly one triangle instance with a 4-wide BVH, a
    triangle soup and an identity transform (the same worlds the w9b
    refill kernels start in the BLAS for, plus the identity rule: the
    raster projects the soup with the world-space camera). Keyed by the
    world's accel handle, as w9bWorlds. */
#pragma once

#include <map>
#include <cstdint>
#include <cuda_runtime.h>

#ifndef BARNEY_W11C
# define BARNEY_W11C 1
#endif
/* w13a FUSE: no k_resolve; the gen-0 fused shade resolves the raster's
   keys (env BN_W13A_FUSE=0 disables at run time) */
#ifndef BARNEY_W13A_FUSE
# define BARNEY_W13A_FUSE 1
#endif

namespace BARNEY_NS {
  namespace rtc {
    namespace w11c {
      struct World {
        const float4 *triV = 0;   // soup (v0, e1, e2) per BVH prim slot
        uint32_t numPrims = 0;
        uint32_t oneGeom  = 0;    // w8OneGeom: hit geomID is 0
      };
      inline std::map<const void *,World> &worlds()
      { static std::map<const void *,World> m; return m; }
      inline const World *world(const void *accel)
      {
        const auto &m = worlds();
        const auto it = m.find(accel);
        return (it == m.end() || !it->second.triV) ? nullptr : &it->second;
      }
      /*! the camera wave of the current frame, recorded by the host
          side of generateRays (per rtc device) */
      struct Frame {
        bool   valid = false;     // perspective pinhole, one device
        float  lens[3], dir00[3], du[3], dv[3];
        float  region[4];         // camera imageRegion
        int    fbW = 0, fbH = 0;  // fb->renderPixels
        const int2 *tileDescs = 0;   // TileDesc (vec2i lower)
        const int  *tileLaunchOrder = 0;
        int    numTiles = 0;
        /*! w13a FUSE: the raster ran without k_resolve; the gen-0 fused
            shade resolves (and re-clears) its keys. Set by w11c::run,
            consumed by the next gen-0 fused shade launch */
        bool   fusedPending = false;
        unsigned long long *keys = 0;
        const float4 *triV = 0;
        int   *counter = 0;
        uint32_t oneGeom = 0;
        const uint4 *bigList = 0;
        int bigCap = 0;
      };
      inline Frame &frame(const void *dev)
      { static std::map<const void *,Frame> m; return m[dev]; }
    }
  }
}
