// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/blockStructuredField.slang Slang version of the
    compute kernels in native/amr/BlockStructuredField.cu */

#include "native/slang/mcGrid.slang.h"
#include "native/slang/blockStructured.slang.h"

RTC_KERNEL_ARGS(BSField_rasterGrids) {
  BlockStructured field;
  MCGrid          grid;
};
/*! gets launched with one thread block per amr block */
RTC_KERNEL(BSField_rasterGrids)
{
  RTC_KERNEL_BEGIN(BSField_rasterGrids);
  const int blockIdx = int(ci.getBlockIdx().x);
  if (blockIdx >= args.field.numBlocks) return;

  const Block block = Block.create(args.field,blockIdx);
  const vec3i dims  = block.dims;
  const int numCells = block.numCells();
  for (int cid=int(ci.getThreadIdx().x);cid<numCells;
       cid+=int(ci.getBlockDim().x)) {
    const vec3i cellID = vec3i(cid % dims.x,
                               (cid / dims.x) % dims.y,
                               cid / (dims.x*dims.y));
    const box3f bounds = block.cellBounds(cellID);
    const float scalar = block.getScalar(cellID);
    rasterBox(args.grid,box4f(vec4f(bounds.lower,scalar),
                              vec4f(bounds.upper,scalar)));
  }
}

RTC_KERNEL_ARGS(BSField_computeWorldBounds) {
  box3f          *worldBounds;
  BlockStructured field;
};
RTC_KERNEL(BSField_computeWorldBounds)
{
  RTC_KERNEL_BEGIN(BSField_computeWorldBounds);
  const int tid = int(ci.getLaunchIndex().x);
  if (tid >= args.field.numBlocks) return;
  atomicExtend(args.worldBounds,
               Block.create(args.field,tid).getDomain());
}

RTC_KERNEL_ARGS(BSField_computeElementBBs) {
  box3f          *primBounds;
  range1f        *primRanges;
  BlockStructured field;
};
RTC_KERNEL(BSField_computeElementBBs)
{
  RTC_KERNEL_BEGIN(BSField_computeElementBBs);
  const int tid = int(ci.getLaunchIndex().x);
  if (tid >= args.field.numBlocks) return;
  const Block block = Block.create(args.field,tid);
  args.primBounds[tid] = block.getDomain();
  if (args.primRanges != nullptr)
    args.primRanges[tid] = block.getValueRange();
}
