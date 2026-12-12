// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/blockStructured.slang.h Block-structured AMR data;
    slang version of native/amr/BlockStructuredField.h and
    native/amr/BlockStructuredCuBQLSampler.h */

#include "native/slang/cubql.slang.h"
#include "native/slang/volume.slang.h"

/*! BlockStructuredField::DD */
struct BlockStructured {
  /*! SpatialField::DD */
  box3f     worldBounds;
  float    *scalars;
  /*! per-block data */
  vec3i    *origins;
  vec3i    *dims;
  int      *levels;
  uint64_t *offsets;

  vec3f     gridOrigin;
  vec3f     gridSpacing;
  int       numBlocks;
  int       _pad;
};

/*! all the data for one block; only gets used on the device */
struct Block {
  vec3i  origin;
  vec3i  dims;
  float  cellSize;
  vec3f  gridOrigin;
  vec3f  gridSpacing;
  float *scalars;

  static Block create(BlockStructured field, int blockID)
  {
    Block block;
    block.origin      = field.origins[blockID];
    block.dims        = field.dims[blockID];
    block.cellSize    = 1.f/float(1<<field.levels[blockID]);
    block.gridOrigin  = field.gridOrigin;
    block.gridSpacing = field.gridSpacing;
    block.scalars     = field.scalars+field.offsets[blockID];
    return block;
  }

  int numCells() { return dims.x*dims.y*dims.z; }

  float getScalar(vec3i cellID)
  { return scalars[cellID.x + cellID.y*dims.x + cellID.z*dims.x*dims.y]; }

  box3f cellBounds(vec3i cellID)
  {
    const vec3f lower = (vec3f(origin+cellID)-.5f)*cellSize;
    return box3f(gridOrigin + gridSpacing*lower,
                 gridOrigin + gridSpacing*(lower + 2.f*cellSize));
  }

  /*! domain in which this block's basis functions are non-zero */
  box3f getDomain()
  {
    return box3f(gridOrigin
                 + gridSpacing*((vec3f(origin)-.5f)*cellSize),
                 gridOrigin
                 + gridSpacing*((vec3f(origin+dims)+.5f)*cellSize));
  }

  range1f getValueRange()
  {
    range1f range = range1f();
    const int count = numCells();
    for (int i=0;i<count;i++)
      range.extend(scalars[i]);
    return range;
  }
};

/*! adds up the basis functions of all blocks that overlap P */
struct BlockVisitor : IPrimVisitor {
  BlockStructured field;
  vec3f P;
  float sumWeightedValues;
  float sumWeights;

  [mutating] bool visit(int blockID)
  {
    const Block block = Block.create(field,blockID);
    if (!block.getDomain().contains(P)) return true;

    const vec3f logicalP      = (P-block.gridOrigin)/block.gridSpacing;
    const vec3f cellCenter000 = (vec3f(block.origin)+.5f)*block.cellSize;
    const vec3f localPos      = (logicalP-cellCenter000)/block.cellSize;
    const vec3f floorPos      = floor(localPos);
    const vec3i idx_lo        = max(vec3i(-1),vec3i(floorPos));
    const vec3f frac_hi       = localPos - floorPos;
    const vec3f frac_lo       = 1.f - frac_hi;
    for (int i=0;i<8;i++) {
      const vec3i corner = vec3i(i&1,(i>>1)&1,(i>>2)&1);
      const vec3i idx    = idx_lo+corner;
      if (any(idx < 0) || any(idx >= block.dims)) continue;
      const vec3f f
        = vec3f(corner.x != 0 ? frac_hi.x : frac_lo.x,
                corner.y != 0 ? frac_hi.y : frac_lo.y,
                corner.z != 0 ? frac_hi.z : frac_lo.z);
      const float weight = f.z*f.y*f.x;
      sumWeights        += weight;
      sumWeightedValues += weight*block.getScalar(idx);
    }
    return true;
  }
};

/*! BlockStructuredCuBQLSampler::DD */
struct BlockStructuredSampler : ISampler {
  BlockStructured field;
  /*! width MUST match BlockStructuredCuBQLSampler::BVH_WIDTH */
  WideBVH<4>      bvh;

  float sample(vec3f P)
  {
    BlockVisitor visitor;
    visitor.field = field;
    visitor.P     = P;
    visitor.sumWeightedValues = 0.f;
    visitor.sumWeights        = 0.f;
    bvh.forEachPrim(P,visitor);
    return (visitor.sumWeights == 0.f)
      ? BARNEY_NAN
      : (visitor.sumWeightedValues / visitor.sumWeights);
  }
};
