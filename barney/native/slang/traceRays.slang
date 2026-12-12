// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


/*! \file native/slang/traceRays.slang Slang version of
    native/kernels/traceRays.dev.cu */

#include "native/slang/trace.slang.h"

/*! vulkan does not allow for infinite rays */
static const float MAX_RAY_LENGTH = 1e30f;

[shader("raygeneration")]
void traceRays(uniform uint64_t unused)
{
  rtcEnableInfAndNan();
  OptixGlobals *lp = getGlobals();
  const int rayID = getLinearLaunchIndex();
  if (rayID >= lp->numRays)
    return;

  Ray *ray = lp->rays + rayID;
  const vec3f org = ray->org;
  vec3f dir = ray->dir;
  if (dir.x == 0.f) dir.x = 1e-6f;
  if (dir.y == 0.f) dir.y = 1e-6f;
  if (dir.z == 0.f) dir.z = 1e-6f;
  const float tMax = min(ray->tMax,MAX_RAY_LENGTH);
  // any of those are fine in optix or embree, but not in vulkan
  if (lp->accel == 0 || !(tMax >= 0.f)
      || !isFinite(dot(org,org)) || !isFinite(dot(dir,dir)))
    return;
  traceRay((AccelHandle)lp->accel,org,dir,0.f,tMax);
}

[shader("miss")]
void miss(uniform uint64_t unused, inout Payload payload)
{}
