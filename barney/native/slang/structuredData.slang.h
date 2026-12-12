// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/structuredData.slang.h */

#include "native/slang/volume.slang.h"

/*! StructuredDataSampler::DD */
struct StructuredDataSampler : ISampler {
  TextureObject texObj;
  vec3f cellGridOrigin;
  vec3f cellGridSpacing;
  vec3i numCells;
  int   _pad;

  float sample(vec3f P)
  {
    const vec3f rel = (P - cellGridOrigin) * rcp(cellGridSpacing);
    if (any(rel < 0.f) || any(rel >= vec3f(numCells)))
      return BARNEY_NAN;
    return tex3D(texObj,rel.x+.5f,rel.y+.5f,rel.z+.5f).x;
  }
};
