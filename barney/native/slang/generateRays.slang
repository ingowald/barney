// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


/*! \file native/slang/generateRays.slang Slang version of the device
    code in native/kernels/generateRays.cu; see there for
    explanations */

#include "rtcore/vulkan/slang/compute.slang.h"
#include "native/slang/frame.slang.h"
#include "native/slang/world.slang.h"

float remapImageRegionCoordinate(float lower, float upper, float screen)
{ return lower + screen * (upper - lower); }

RTC_KERNEL_ARGS(_generateRays) {
  Camera      camera;
  Renderer    renderer;
  int         accumID;
  vec2i       fbSize;
  int        *d_count;
  SingleQueue rayQueue;
  TileDesc   *tileDescs;
  uint8_t     enablePerRayDebug;
};

RTC_KERNEL(_generateRays)
{
  RTC_KERNEL_BEGIN(_generateRays);
  const Camera   camera   = args.camera;
  const Renderer renderer = args.renderer;
  const int      accumID  = args.accumID;
  const vec2i    fbSize   = args.fbSize;

  const int tileID   = int(ci.getBlockIdx().x);
  const int lPixelID = int(ci.getThreadIdx().x);
  const vec2i tileOffset = args.tileDescs[tileID].lower;
  const int ix = (lPixelID % tileSize) + tileOffset.x;
  const int iy = (lPixelID / tileSize) + tileOffset.y;

  Ray ray = {};
  PathState state = {};
  state.misWeight = 0.f;
  state.pixelID   = tileID * pixelsPerTile + lPixelID;
  Random rand = Random.create(uint(ix+fbSize.x*accumID),
                              uint(iy+fbSize.y*accumID));
  ray.rngSeed.state = RNG_INITIAL_STATE;
  ray.rngSeed.seed(uint(ix+accumID*fbSize.x),uint(iy));

  float pixel_u = .5f;
  float pixel_v = .5f;
  if (accumID != 0) {
    pixel_u = rand.get();
    pixel_v = rand.get();
  }
  const float image_u
    = remapImageRegionCoordinate(camera.imageRegion.x,
                                 camera.imageRegion.z,
                                 (ix+pixel_u)/float(fbSize.x));
  const float image_v
    = remapImageRegionCoordinate(camera.imageRegion.y,
                                 camera.imageRegion.w,
                                 (iy+pixel_v)/float(fbSize.y));
  if (camera.type == CAMERA_PERSPECTIVE) {
    const PerspectiveCamera perspective = camera.perspective;
    const float aspect
      = perspective.aspect > 0.f
      ? perspective.aspect
      : fbSize.x / float(fbSize.y);
    ray.org = perspective.lens_00;
    vec3f ray_dir
      = perspective.dir_00
      + (aspect*(image_u - .5f)) * perspective.dir_du
      + (image_v - .5f)          * perspective.dir_dv;

    if (perspective.apertureRadius > 0.f) {
      const vec3f lens_du    = normalize(perspective.dir_du);
      const vec3f lens_dv    = normalize(perspective.dir_dv);
      const vec3f lensNormal = cross(lens_du,lens_dv);

      const vec3f D = normalize(ray_dir);
      const vec3f pointOnImagePlane
        = D * (perspective.focusDistance / abs(dot(D,lensNormal)));
      float lu = 0.f;
      float lv = 0.f;
      if (accumID != 0) {
        while (true) {
          lu = 2.f*rand.get()-1.f;
          lv = 2.f*rand.get()-1.f;
          if (lu*lu+lv*lv <= 1.f) break;
        }
      }
      const vec3f lensOffset
        = (perspective.apertureRadius * lu) * lens_du
        + (perspective.apertureRadius * lv) * lens_dv;
      ray.org += lensOffset;
      ray_dir = normalize(pointOnImagePlane - lensOffset);
    } else {
      ray_dir = normalize(ray_dir);
    }
    ray.dir = ray_dir;
    ray.org += perspective.nearClip * ray_dir;
  } else if (camera.type == CAMERA_ORTHOGRAPHIC) {
    const OrthographicCamera orthographic = camera.getOrthographic();
    ray.dir = normalize(orthographic.dir);
    ray.org
      = orthographic.org_00
      + ((image_u-.5f)*orthographic.aspect*orthographic.height)
      * orthographic.org_du
      + ((image_v-.5f)*orthographic.height)
      * orthographic.org_dv;
  } else if (camera.type == CAMERA_OMNIDIRECTIONAL) {
    const affine3f toWorld = camera.getOmniToWorld();
    ray.org = toWorld.p;
    ray.dir = xfmVector(toWorld,uvToUnitVector(image_u,image_v));
  }

  ray.clearHit(1e30f);
  // Apply cutting plane (disabled if w < -1e28f)
  if (renderer.cutPlane.w > -1e28f) {
    const vec3f N = renderer.cutPlane.xyz;
    const float dist_org = dot(N,ray.org) + renderer.cutPlane.w;
    const float denom    = dot(N,ray.dir);
    if (dist_org >= 0.f) {
      // camera on visible side: clip where ray exits the half-space
      if (denom < 0.f)
        ray.tMax = min(ray.tMax,-dist_org / denom);
    } else {
      // camera on invisible side: advance origin to where ray enters
      // the visible half-space, so interior geometry is reachable
      if (denom > 0.f)
        ray.org += (-dist_org / denom) * ray.dir;
      else
        // ray never enters visible side: show nothing
        ray.tMax = 0.f;
    }
  }
  state.numDiffuseBounces = 0;
  state.numVolumeBounces  = 0;

  const float t = (iy+.5f)/float(fbSize.y);
  vec4f bgColor
    = (renderer.bgColor.w >= 0.f)
    ? renderer.bgColor
    : ((1.f - t)*vec4f(0.9f, 0.9f, 0.9f,1.f)
       + t *     vec4f(0.15f, 0.25f, .8f,1.f));
  if (renderer.bgTexture != nullptr) {
    const float bg_u = ((ix + pixel_u+.5f) / float(fbSize.x-1.f));
    const float bg_v = ((iy + pixel_v+.5f) / float(fbSize.y-1.f));
    bgColor = tex2D(renderer.bgTexture,bg_u,bg_v);
  }
  state.missColor  = bgColor.xyz;
  state.missAlpha  = bgColor.w;
  state.throughput = vec3f(1.f);

  const int pos = atomicAdd(args.d_count,1);
  args.rayQueue.rays[pos]   = ray;
  args.rayQueue.states[pos] = state;
  const HitIDs noHit = { BARNEY_INF,-1,-1,-1 };
  args.rayQueue.hitIDs[pos] = noHit;
}
