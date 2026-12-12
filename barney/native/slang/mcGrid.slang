// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/mcGrid.slang Compute kernels for macro-cell
    grids; slang version of the kernels in native/volume/MCGrid.cu and
    native/volume/StructuredData.cu */

#include "native/slang/mcGrid.slang.h"

/*! how many cells (in each dimension) of a structured volume will go
    into a macro cell; MUST match value in StructuredData.cu */
static const int cellsPerMC = 8;

RTC_KERNEL_ARGS(clearMCs) { MCGrid grid; };
RTC_KERNEL(clearMCs)
{
  RTC_KERNEL_BEGIN(clearMCs);
  const int ix = int(ci.getLaunchIndex().x);
  if (ix >= args.grid.numCells()) return;
  args.grid.scalarRanges[ix] = range1f();
}

RTC_KERNEL_ARGS(mapMCs) { MajorantsGrid mcGrid; TransferFunction xf; };
RTC_KERNEL(mapMCs)
{
  RTC_KERNEL_BEGIN(mapMCs);
  const int ix = int(ci.getLaunchIndex().x);
  if (ix >= args.mcGrid.grid.numCells()) return;
  args.mcGrid.majorants[ix]
    = args.xf.majorant(args.mcGrid.grid.scalarRanges[ix]);
}

RTC_KERNEL_ARGS(StructuredData_computeMCs) {
  MCGrid        mcGrid;
  vec3i         numScalars;
  TextureObject scalars;
};
/*! computes macro-cell information for a 3D structured data grid */
RTC_KERNEL(StructuredData_computeMCs)
{
  RTC_KERNEL_BEGIN(StructuredData_computeMCs);
  const int tid = int(ci.getLaunchIndex().x);
  if (tid >= args.mcGrid.numCells()) return;
  const vec3i mcID = args.mcGrid.cellID(tid);

  range1f scalarRange = range1f();
  for (int iiz=0;iiz<=cellsPerMC;iiz++)
    for (int iiy=0;iiy<=cellsPerMC;iiy++)
      for (int iix=0;iix<=cellsPerMC;iix++) {
        const vec3i scalarID = mcID*cellsPerMC + vec3i(iix,iiy,iiz);
        if (any(scalarID >= args.numScalars)) continue;
        scalarRange.extend(tex3D(args.scalars,
                                 float(scalarID.x),
                                 float(scalarID.y),
                                 float(scalarID.z)).x);
      }
  args.mcGrid.scalarRanges[tid] = scalarRange;
}
