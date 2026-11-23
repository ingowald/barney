// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* camera-ray generation for one pixel, shared by _generateRays and (w4c,
   BARNEY_SHADE_CAMVIRT) the gen-0 fused shading kernel, which recomputes
   its camera ray, path state and miss color from the queue slot instead
   of reading them back from the queue. Both callers run this same code,
   so the values agree. */
#pragma once

#include "native/render/Ray.h"
#include "native/Camera.h"
#include "native/ImageRegion.h"
#include "native/render/Renderer.h"
#include "native/fb/TiledFB.h"

/* w4c: split frames (Ray.h) skip the gen-0 state and miss-color queue
   arrays: _shadeRaysFusedG0 recomputes them (and the camera ray) from
   the queue slot */
#ifndef BARNEY_SHADE_CAMVIRT
# define BARNEY_SHADE_CAMVIRT 1
#endif

namespace BARNEY_NS {
  namespace native {

/* pixel block per warp: 1 = 4x8 (default; 0 = 8x4 as before: 4x8 is
   0.3-1.1% faster on blobs/mixed/spheres/alpha; 5 = 2x16 makes gen-0
   m3 at 125M 10% faster but costs 0.5-1.5% elsewhere) */
#ifndef BARNEY_GEN_WARP_SHAPE
# define BARNEY_GEN_WARP_SHAPE 1
#endif
    /*! the gen-0 queue slot -> pixel mapping of _generateRays (w4c
        BARNEY_SHADE_CAMVIRT) */
    struct CamVirtArgs {
      const TileDesc *tileDescs;
      const int      *tileLaunchOrder;
      vec2i           renderSize;
      /*! w11b SPEC: the trace launch params' numRays on the device (the
          generation's true ray count); null = use numRays */
      const int      *w11bCnt;
      /*! w13a FUSE (gen 0 only): the w11c raster's per-slot keys (t bits
          << 32 | soup slot, ~0 = miss) instead of hit records; the shade
          resolves them and leaves them (and the piece counter) clean */
      unsigned long long *w13Keys;
      const float4       *w13TriV;
      int                *w13Counter;
      uint32_t            w13OneGeom;
      /*! w13a BIGL: the raster's big-triangle list (count w13Counter[2]) */
      const uint4        *w13Big;
      int                 w13BigCap;
    };
#if RTC_DEVICE_CODE
    /*! pixel (lx,ly) inside its 32x32 tile of the tile-local ray slot
        lPixelID (warp = lPixelID/32, lane = lPixelID%32) */
    inline __rtc_device void genSlotPixel(int lPixelID, int &lx, int &ly)
    {
      const int warpInTile = lPixelID / 32, laneInWarp = lPixelID % 32;
#if BARNEY_GEN_WARP_SHAPE == 1
      // 4x8 pixel blocks, warps row-major
      lx = (warpInTile % 8) * 4 + (laneInWarp % 4);
      ly = (warpInTile / 8) * 8 + (laneInWarp / 4);
#elif BARNEY_GEN_WARP_SHAPE == 2
      // 8x4 pixel blocks, warps in Morton order over the 4x8 block grid
      const int wx = (warpInTile & 1) | ((warpInTile >> 1) & 2);
      const int wy = ((warpInTile >> 1) & 1) | ((warpInTile >> 2) & 6);
      lx = wx * 8 + (laneInWarp % 8);
      ly = wy * 4 + (laneInWarp / 8);
#elif BARNEY_GEN_WARP_SHAPE == 5
      // 2x16 pixel blocks, warps row-major
      lx = (warpInTile % 16) * 2 + (laneInWarp % 2);
      ly = (warpInTile / 16) * 16 + (laneInWarp / 2);
#elif BARNEY_GEN_WARP_SHAPE == 6
      // 4x8 pixel blocks, warps in Morton order over the 8x4 block grid
      const int wx = (warpInTile & 1) | ((warpInTile >> 1) & 2) | ((warpInTile >> 2) & 4);
      const int wy = ((warpInTile >> 1) & 1) | ((warpInTile >> 2) & 2);
      lx = wx * 4 + (laneInWarp % 4);
      ly = wy * 8 + (laneInWarp / 4);
#elif BARNEY_GEN_WARP_SHAPE == 7
      // 4x8 pixel blocks, warps column-major (a 256-thread block is an
      // 8x32 strip)
      lx = (warpInTile / 4) * 4 + (laneInWarp % 4);
      ly = (warpInTile % 4) * 8 + (laneInWarp / 4);
#elif BARNEY_GEN_WARP_SHAPE == 8
      // 8x4 pixel blocks, warps column-major
      lx = (warpInTile / 8) * 8 + (laneInWarp % 8);
      ly = (warpInTile % 8) * 4 + (laneInWarp / 8);
#elif BARNEY_GEN_WARP_SHAPE == 3
      // 8x4 pixel blocks; lanes in Morton order inside the block
      const int mx = (laneInWarp & 1) | ((laneInWarp >> 1) & 2) | ((laneInWarp >> 2) & 4);
      const int my = ((laneInWarp >> 1) & 1) | ((laneInWarp >> 2) & 2);
      lx = (warpInTile % 4) * 8 + mx;
      ly = (warpInTile / 4) * 4 + my;
#else
      lx = (warpInTile % 4) * 8 + (laneInWarp % 8);
      ly = (warpInTile / 4) * 4 + (laneInWarp / 8);
#endif
    }

    inline __rtc_device
    vec3f uvToWorld(const affine3f &toWorld,
                    float f_x,
                    float f_y)
    {
      const float phi   = TWO_PI * f_x;
      const float theta = ONE_PI * f_y;

      vec3f dir;
      dir.z = cosf(theta);
      dir.x = cosf(phi)*sinf(theta);
      dir.y = sinf(phi)*sinf(theta);

      return xfmVector(toWorld,dir);
    }

    /*! the camera ray, path state (all but pixelID) and miss color of
        pixel (ix,iy), exactly as _generateRays makes them. zeroRay:
        start from an all-zero ray (BARNEY_GEN_FIXED). Debug flags are
        cleared (the caller may set them). */
    template<bool zeroRay, bool withMiss = true>
    inline __rtc_device
    void makeCameraRay(const Camera::DD &camera,
                       const vec4f &cutPlane,
                       const Renderer::DD *renderer,
                       int accumID, vec2i fbSize, int ix, int iy,
                       Ray &ray, PathState &state)
    {
      if (zeroRay) {
        // every byte of a written chunk is defined (hit data of a miss ray
        // is never read; zero rather than garbage)
        memset((void*)&ray,0,sizeof(ray));
        ray.rngSeed = RNGSeed(); // keep its default state (seed() xors in)
        state.numVolumeBounces = 0;
      }
      state.misWeight = 0.f;
      Random rand(unsigned(ix+fbSize.x*accumID),
                  unsigned(iy+fbSize.y*accumID));
      ray.rngSeed.seed(ix+accumID*fbSize.x,iy);

      float pixel_u = ((accumID == 0) ? .5f : rand());
      float pixel_v = ((accumID == 0) ? .5f : rand());
      const float pixelNDC_u = ((ix+pixel_u)/float(fbSize.x));
      const float pixelNDC_v = ((iy+pixel_v)/float(fbSize.y));
      const float image_u
        = remapImageRegionCoordinate(camera.imageRegion.x,
                                     camera.imageRegion.z,
                                     pixelNDC_u);
      const float image_v
        = remapImageRegionCoordinate(camera.imageRegion.y,
                                     camera.imageRegion.w,
                                     pixelNDC_v);
      float aspect = fbSize.x / float(fbSize.y);
      if (camera.type == Camera::PERSPECTIVE) {
        auto &perspective = camera.perspective;
        ray.org  = perspective.lens_00;
        vec3f ray_dir
          = perspective.dir_00
          + (1.f*aspect*(image_u - .5f)) * perspective.dir_du
          + (1.f*(image_v - .5f)) * perspective.dir_dv;

        if (perspective.apertureRadius > 0.f) {
          vec3f lens_du = normalize(perspective.dir_du);
          vec3f lens_dv = normalize(perspective.dir_dv);
          vec3f lensNormal  = cross(lens_du,lens_dv);

          vec3f D = normalize(ray_dir);
          vec3f pointOnImagePlane
            = D * (perspective.focusDistance / fabsf(dot(D,lensNormal)));
          float lu, lv;
          if (accumID == 0) {
            lu = lv = 0.f;
          } else {
            while (true) {
              lu = 2.f*rand()-1.f;
              lv = 2.f*rand()-1.f;
              float f = lu*lu+lv*lv;
              if (f > 1.f) continue;
              break;
            }
          }
          vec3f lensOffset
            = (perspective.apertureRadius * lu) * lens_du
            + (perspective.apertureRadius * lv) * lens_dv;
          ray.org += lensOffset;
          ray_dir = normalize(pointOnImagePlane - lensOffset);
        } else {
          ray_dir = normalize(ray_dir);
        }
        ray.dir = ray_dir;
        ray.org += camera.perspective.nearClip * ray_dir;
      } else if (camera.type == Camera::ORTHOGRAPHIC) {
        auto &orthographic = camera.orthographic;
        ray.dir = normalize(orthographic.dir);
        ray.org
          = orthographic.org_00
          + ((image_u-.5f)*orthographic.aspect*orthographic.height)
          * orthographic.org_du
          + ((image_v-.5f)*orthographic.height)
          * orthographic.org_dv;
      } else if (camera.type == Camera::OMNIDIRECTIONAL) {
        auto &omni = camera.omni;
        ray.org
          = omni.toWorld.p;
        ray.dir =
          uvToWorld(omni.toWorld,image_u,image_v);
       }

      ray._dbg        = 0;
      ray.crosshair   = 0;

      ray.clearHit();
      ray.isShadowRay = false;
      ray.isInMedium  = false;
      ray.tMax        = 1e30f;
      // Apply cutting plane (disabled if w < -1e28f)
      if (cutPlane.w > -1e28f) {
        vec3f N = vec3f(cutPlane.x,
                        cutPlane.y,
                        cutPlane.z);
        float d_plane  = cutPlane.w;
        float dist_org = dot(N, ray.org) + d_plane;
        float denom    = dot(N, ray.dir);
        if (dist_org >= 0.f) {
          // camera on visible side: clip where ray exits the half-space
          if (denom < 0.f) {
            float t_cut  = -dist_org / denom;
            ray.tMax = min(ray.tMax, t_cut);
          }
        } else {
          // camera on invisible side: advance origin to where ray enters
          // the visible half-space, so interior geometry is reachable
          if (denom > 0.f) {
            float t_entry = -dist_org / denom;
            ray.org += t_entry * ray.dir;
            // ray now starts on the plane; tMax stays 1e30f
          } else {
            ray.tMax = 0.f; // ray never enters visible side: show nothing
          }
        }
      }
#ifndef BARNEY_GEN_SKIP_PAD
# define BARNEY_GEN_SKIP_PAD 0
#endif
#if BARNEY_GEN_SKIP_PAD
      // padding pixels of the last tile row/column are never linearized:
      // an empty ray interval makes trace cull them at the root, and
      // shading treats them as misses (no shadow or bounce rays)
      if (ix >= fbSize.x || iy >= fbSize.y)
        ray.tMax = -1.f;
#endif
      state.numDiffuseBounces = 0;
#if BARNEY_USE_MULTI_SCATTERING
      state.numVolumeBounces = 0;
#endif
      state.throughput = 1.f;
      if (!withMiss) return;
      const Renderer::DD &rd = *renderer;
      const float t = (iy+.5f)/float(fbSize.y);
      // for *primary* rays we pre-initialize basecolor to a background
      // color; this way the shaderays function doesn't have to reverse
      // engineer pixel pos etc
      vec4f bgColor
        = (rd.bgColor.w >= 0.f)
        ? rd.bgColor
        : ((1.0f - t)*vec4f(0.9f, 0.9f, 0.9f,1.f)
           + t *      vec4f(0.15f, 0.25f, .8f,1.f));
      if (rd.bgTexture) {
        float bg_u = ((ix + pixel_u+.5f) / float(fbSize.x-1.f));
        float bg_v = ((iy + pixel_v+.5f) / float(fbSize.y-1.f));
        vec4f v = rtc::tex2D<vec4f>(rd.bgTexture, bg_u, bg_v);
        bgColor = v;
      }
      (vec4f&)ray.missColor = bgColor;
    }

    /*! BARNEY_GEN_FIXED queue slot q of the camera wave: tile slot
        q/1024 (tileLaunchOrder), pixel genSlotPixel(q%1024) */
    template<bool zeroRay>
    inline __rtc_device
    void cameraRayOfSlot(const CamVirtArgs &cv,
                         const Camera::DD &camera,
                         const Renderer::DD &renderer,
                         int accumID, int q,
                         Ray &ray, PathState &state)
    {
      const int tileSlot = q >> 10;
      const int tileID = cv.tileLaunchOrder ? cv.tileLaunchOrder[tileSlot] : tileSlot;
      int lx, ly;
      genSlotPixel(q & 1023,lx,ly);
      const vec2i lower = cv.tileDescs[tileID].lower;
      state.pixelID = tileID * (tileSize*tileSize) + ly*tileSize + lx;
      makeCameraRay<zeroRay>(camera,renderer.cutPlane,&renderer,accumID,
                             cv.renderSize,lx + lower.x,ly + lower.y,
                             ray,state);
    }

#endif
  }
}
