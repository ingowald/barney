// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/nanovdbMCs.slang Compute kernels that compute
    macro cells for NanoVDB grids; slang version of
    NanoVDBData_computeMCs() in native/volume/NanoVDB.cu, and of
    scalarRange() in native/volume/NanoVDBHelpers.h. This is the only
    device code that uses double precision */

#include "native/slang/mcGrid.slang.h"
#include "native/slang/nanovdb.slang.h"

struct Interval { float lower, upper; };

/*! next larger float */
float nextUp(float f)
{
  if (isNaN(f) || f == BARNEY_INF) return f;
  if (f == 0.f) return asfloat(1u);
  const uint bits = asuint(f);
  return asfloat(f > 0.f ? bits+1 : bits-1);
}
/*! next smaller float */
float nextDown(float f) { return -nextUp(-f); }

/*! conservative conversion to float */
float down(double x) { return nextDown(float(x)); }
float up(double x)   { return nextUp(float(x)); }

// Enclose the actual float inverse map, including subtraction, products,
// additions (fused or unfused), centering and clamping. Mapping only index
// blocks to world cells is not conservative under rotations or shear.
range1f scalarRange<BuildType : INanoVDBType>(uint *grid,
                                              vec3i indexLower,
                                              vec3i indexUpper,
                                              double worldLower[3],
                                              double worldUpper[3])
{
  pnanovdb_buf_t buf;
  buf.data = grid;
  const pnanovdb_map_handle_t map = getMap(buf);
  Interval translated[3];
  for (int j=0;j<3;j++) {
    const double ofs = double(pnanovdb_map_get_vecf(buf,map,uint(j)));
    translated[j].lower = down(double(down(worldLower[j])) - ofs);
    translated[j].upper = up(double(up(worldUpper[j])) - ofs);
  }
  vec3i lo, hi;
  for (int i=0;i<3;i++) {
    Interval sum = { 0.f, 0.f };
    for (int j=2;j>=0;--j) {
      const double m = double(pnanovdb_map_get_invmatf(buf,map,uint(3*i+j)));
      const double a = m * double(translated[j].lower);
      const double b = m * double(translated[j].upper);
      sum.lower = down(double(sum.lower) + double(down(min(a,b))));
      sum.upper = up(double(sum.upper) + double(up(max(a,b))));
    }
    const float lower = down(double(sum.lower) - double(.5f));
    const float upper = up(double(sum.upper) - double(.5f));
    // A whole-axis fallback handles overflow without a near-singular cutoff.
    lo[i] = indexLower[i];
    hi[i] = indexUpper[i];
    if (isFinite(lower) && isFinite(upper)) {
      const double minIndex = double(indexLower[i]);
      const double maxIndex = double(indexUpper[i]);
      const double l = max(minIndex,min(maxIndex,double(lower)));
      const double u = max(minIndex,min(maxIndex,double(upper)));
      lo[i] = int(floor(l));
      hi[i] = int(min(maxIndex,floor(u)+double(1.f)));
    }
  }

  // Accessors include stored inactive values, tiles and background;
  // active-only statistics cannot.
  NanoVDBAccessor<BuildType> acc = NanoVDBAccessor<BuildType>.create(grid);
  range1f range = range1f();
  // (loop over number of cells, to be safe with indices close to INT_MAX)
  const vec3i count = hi-lo+1;
  for (int iz=0;iz<count.z;iz++)
    for (int iy=0;iy<count.y;iy++)
      for (int ix=0;ix<count.x;ix++)
        range.extend(acc.getValue(lo+vec3i(ix,iy,iz)));

  // Three levels of float lerps can round slightly outside the convex hull.
  const double error
    = double(32.f * asfloat(0x34000000u)/*2^-23*/)
    * double(max(abs(range.lower),abs(range.upper)));
  return range1f(down(double(range.lower)-error),
                 up(double(range.upper)+error));
}

void computeMCs<BuildType : INanoVDBType>(int tid,
                                          MCGrid mcGrid,
                                          NanoVDBData data)
{
  if (tid >= mcGrid.numCells()) return;
  const vec3i mcID = mcGrid.cellID(tid);

  double lo[3], hi[3];
  for (int i=0;i<3;i++) {
    const double origin  = double(mcGrid.gridOrigin[i]);
    const double spacing = double(mcGrid.gridSpacing[i]);
    lo[i] = origin + double(mcID[i])   * spacing;
    hi[i] = origin + double(mcID[i]+1) * spacing;
  }
  mcGrid.scalarRanges[tid]
    = scalarRange<BuildType>(data.gridData,data.indexLower,data.indexUpper,
                             lo,hi);
}

#define DEFINE_KERNEL(name,BuildType)                                   \
  RTC_KERNEL_ARGS(name) { MCGrid mcGrid; NanoVDBData data; };           \
  RTC_KERNEL(name)                                                      \
  {                                                                     \
    RTC_KERNEL_BEGIN(name);                                             \
    computeMCs<BuildType>(int(ci.getLaunchIndex().x),                   \
                          args.mcGrid,args.data);                       \
  }

// names are what rtcore/vulkan/Compute.cpp turns the names of the
// respective C++ template instantiations into
DEFINE_KERNEL(NanoVDBData_computeMCs_float,NanoVDBFloat)
DEFINE_KERNEL(NanoVDBData_computeMCs_Fp4,  NanoVDBFp4)
DEFINE_KERNEL(NanoVDBData_computeMCs_Fp8,  NanoVDBFp8)
DEFINE_KERNEL(NanoVDBData_computeMCs_Fp16, NanoVDBFp16)
DEFINE_KERNEL(NanoVDBData_computeMCs_FpN,  NanoVDBFpN)
