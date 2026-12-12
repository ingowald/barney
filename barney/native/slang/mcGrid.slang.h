// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/mcGrid.slang.h Helper functions for building
    macro-cell grids; slang version of native/volume/MCGrid.cuh */

#include "rtcore/vulkan/slang/compute.slang.h"
#include "native/slang/volume.slang.h"

/*! rasters a given 4D-(space-and-value)-primitive into the given
    grid; computing all grid cells that this prim covers, and doing,
    for each cell, an atomic min/max based on the prim's value range
    (its min/max .w values). Note this does raster boxes that are flat
    in one or more dimensions */
void rasterBox(MCGrid grid, box4f primBounds)
{
  if (any(primBounds.lower.xyz > primBounds.upper.xyz)) return;

  const vec3f rcp_spacing = rcp(grid.gridSpacing);
  vec3i lo = vec3i((primBounds.lower.xyz-grid.gridOrigin)*rcp_spacing);
  vec3i hi = vec3i((primBounds.upper.xyz-grid.gridOrigin)*rcp_spacing);
  lo = min(max(lo,vec3i(0)),grid.dims-1);
  hi = min(max(hi,vec3i(0)),grid.dims-1);

  for (int iz=lo.z;iz<=hi.z;iz++)
    for (int iy=lo.y;iy<=hi.y;iy++)
      for (int ix=lo.x;ix<=hi.x;ix++) {
        const uint64_t cellID
          = ix
          + iy * uint64_t(grid.dims.x)
          + iz * uint64_t(grid.dims.x) * uint64_t(grid.dims.y);
        range1f *cell = grid.scalarRanges + cellID;
        fatomicMin(&cell->lower,primBounds.lower.w);
        fatomicMax(&cell->upper,primBounds.upper.w);
      }
}
