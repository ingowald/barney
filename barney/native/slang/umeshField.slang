// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/umeshField.slang Slang version of the compute
    kernels in native/umesh/common/UMeshField.cu */

#include "native/slang/mcGrid.slang.h"
#include "native/slang/umesh.slang.h"

/*! how often to split each tet (across its longest edge) before
    rastering the bounding boxes of what's left */
static const int numTetSplits = 5;

void splitLongestEdge(inout vec4f V[4], bool secondHalf)
{
  // vertices that are not on the split edge, for each possible edge
  const int4 edges[6] = {
    int4(0,1,2,3), int4(0,2,1,3), int4(0,3,1,2),
    int4(1,2,0,3), int4(1,3,0,2), int4(2,3,0,1)
  };
  int   longest = 0;
  float maxLen  = -1.f;
  for (int i=0;i<6;i++) {
    const float len = length(V[edges[i].y].xyz-V[edges[i].x].xyz);
    if (len > maxLen) {
      maxLen  = len;
      longest = i;
    }
  }
  const int4  e   = edges[longest];
  const vec4f mid = .5f*(V[e.x]+V[e.y]);
  const vec4f v1  = V[e.z];
  const vec4f v2  = V[e.w];
  const vec4f v3  = secondHalf ? V[e.y] : V[e.x];
  V[0] = mid;
  V[1] = v1;
  V[2] = v2;
  V[3] = v3;
}

RTC_KERNEL_ARGS(umeshRasterCells) { UMesh mesh; MCGrid grid; };
RTC_KERNEL(umeshRasterCells)
{
  RTC_KERNEL_BEGIN(umeshRasterCells);
  const int cellIdx = int(ci.getLaunchIndex().x);
  if (cellIdx >= args.mesh.numCells) return;

  if (UMesh.numVerticesOf(int(args.mesh.cellTypes[cellIdx])) != 4) {
    rasterBox(args.grid,getCellBounds(args.mesh,cellIdx));
    return;
  }

  vec4f tet[MAX_ELEMENT_SIZE];
  if (!args.mesh.getVertices(cellIdx,4,tet)) return;
  // slang doesn't have recursion, so do a separate walk from the root
  // to each of the leaves
  for (int leaf=0;leaf<(1<<numTetSplits);leaf++) {
    vec4f V[4] = { tet[0], tet[1], tet[2], tet[3] };
    for (int level=0;level<numTetSplits;level++)
      splitLongestEdge(V,((leaf>>level)&1) != 0);
    box4f bounds = box4f();
    for (int i=0;i<4;i++) bounds.extend(V[i]);
    if (any(bounds.lower.xyz >= bounds.upper.xyz)) continue;
    rasterBox(args.grid,bounds);
  }
}

bool isFiniteBox(vec4f lower, vec4f upper)
{
  // written such that this also fails for NaNs
  return all(abs(lower) < 1e37f) && all(abs(upper) < 1e37f);
}

/*! cuBQL BVH build assumes finite, non-inverted prim boxes. Invalid
    connectivity yields empty bounds from getCellBounds; change those to
    a tiny finite box; sampling still rejects bad cells in eltScalar */
box4f sanitizeBounds(UMesh mesh, box4f bounds)
{
  if (!bounds.empty() && isFiniteBox(bounds.lower,bounds.upper))
    return bounds;
  const box3f world = mesh.worldBounds;
  if (!world.empty()
      && isFiniteBox(vec4f(world.lower,0.f),vec4f(world.upper,0.f))) {
    const vec3f mid = world.center();
    return box4f(vec4f(mid-1e-3f,0.f),vec4f(mid+1e-3f,1.f));
  }
  return box4f(vec4f(0.f),vec4f(1.f));
}

RTC_KERNEL_ARGS(umeshComputeElementBBs) {
  UMesh    mesh;
  box3f   *primBounds;
  range1f *primRanges;
};
RTC_KERNEL(umeshComputeElementBBs)
{
  RTC_KERNEL_BEGIN(umeshComputeElementBBs);
  const int tid = int(ci.getLaunchIndex().x);
  if (tid >= args.mesh.numCells) return;
  const box4f bounds = sanitizeBounds(args.mesh,getCellBounds(args.mesh,tid));
  args.primBounds[tid] = box3f(bounds.lower.xyz,bounds.upper.xyz);
  if (args.primRanges != nullptr)
    args.primRanges[tid] = range1f(bounds.lower.w,bounds.upper.w);
}

RTC_KERNEL_ARGS(umeshComputeWorldBounds) {
  UMesh  mesh;
  box3f *worldBounds;
};
RTC_KERNEL(umeshComputeWorldBounds)
{
  RTC_KERNEL_BEGIN(umeshComputeWorldBounds);
  const int tid = int(ci.getLaunchIndex().x);
  if (tid >= args.mesh.numCells) return;
  const box4f bounds = getCellBounds(args.mesh,tid);
  atomicExtend(args.worldBounds,
               box3f(bounds.lower.xyz,bounds.upper.xyz));
}
