// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/nanovdb.slang.h Sampling of NanoVDB grids; slang
    version of native/volume/NanoVDB.h */

#include "native/slang/volume.slang.h"

// have PNanoVDB read from device pointers, not from structured buffers
#define PNANOVDB_HLSL
#define PNANOVDB_ADDRESS_64
#define PNANOVDB_BUF_CUSTOM
struct pnanovdb_buf_t { uint *data; };
uint pnanovdb_buf_read_uint32(pnanovdb_buf_t buf, uint64_t byte_offset)
{ return buf.data[byte_offset>>2]; }
uint64_t pnanovdb_buf_read_uint64(pnanovdb_buf_t buf, uint64_t byte_offset)
{ return ((uint64_t *)buf.data)[byte_offset>>3]; }
// we never write
void pnanovdb_buf_write_uint32(pnanovdb_buf_t buf, uint64_t byte_offset,
                               uint value) {}
void pnanovdb_buf_write_uint64(pnanovdb_buf_t buf, uint64_t byte_offset,
                               uint64_t value) {}
#define pnanovdb_grid_type_t uint

/* PNanoVDB has a table with lots of constants for each type of grid,
   and looks up values in there all over the place. Compilers end up
   making a copy of that entire table for each of those, which leads to
   absurdly large code (and compile times). For all the types that we
   support most of these constants are the same, though, so use those
   directly. See 'pnanovdb_grid_type_constants' for what these are */
#define PNANOVDB_GRID_TYPE_GET(grid_typeIn,nameIn)      \
  BARNEY_NANOVDB_##nameIn(grid_typeIn)
#define BARNEY_NANOVDB_IF_FLOAT(gridType,ifFloat,otherwise)             \
  ((gridType) == PNANOVDB_GRID_TYPE_FLOAT ? (ifFloat) : (otherwise))
#define BARNEY_NANOVDB_root_off_background(gridType) 28u
#define BARNEY_NANOVDB_root_off_min(gridType)        32u
#define BARNEY_NANOVDB_root_off_max(gridType)        36u
#define BARNEY_NANOVDB_root_off_ave(gridType)        40u
#define BARNEY_NANOVDB_root_off_stddev(gridType)     44u
#define BARNEY_NANOVDB_root_size(gridType)           64u
#define BARNEY_NANOVDB_value_stride_bits(gridType)      \
  BARNEY_NANOVDB_IF_FLOAT(gridType,32u,0u)
#define BARNEY_NANOVDB_table_stride(gridType)        8u
#define BARNEY_NANOVDB_root_tile_off_value(gridType) 20u
#define BARNEY_NANOVDB_root_tile_size(gridType)      32u
#define BARNEY_NANOVDB_upper_off_min(gridType)       8224u
#define BARNEY_NANOVDB_upper_off_max(gridType)       8228u
#define BARNEY_NANOVDB_upper_off_ave(gridType)       8232u
#define BARNEY_NANOVDB_upper_off_stddev(gridType)    8236u
#define BARNEY_NANOVDB_upper_off_table(gridType)     8256u
#define BARNEY_NANOVDB_lower_off_min(gridType)       1056u
#define BARNEY_NANOVDB_lower_off_max(gridType)       1060u
#define BARNEY_NANOVDB_lower_off_ave(gridType)       1064u
#define BARNEY_NANOVDB_lower_off_stddev(gridType)    1068u
#define BARNEY_NANOVDB_lower_off_table(gridType)     1088u
#define BARNEY_NANOVDB_leaf_off_min(gridType)           \
  BARNEY_NANOVDB_IF_FLOAT(gridType,80u,88u)
#define BARNEY_NANOVDB_leaf_off_max(gridType)           \
  BARNEY_NANOVDB_IF_FLOAT(gridType,84u,90u)
#define BARNEY_NANOVDB_leaf_off_ave(gridType)           \
  BARNEY_NANOVDB_IF_FLOAT(gridType,88u,92u)
#define BARNEY_NANOVDB_leaf_off_stddev(gridType)        \
  BARNEY_NANOVDB_IF_FLOAT(gridType,92u,94u)
#define BARNEY_NANOVDB_leaf_off_table(gridType)      96u
#include <nanovdb/PNanoVDB.h>

/*! one of the types that NanoVDB can store floats as */
interface INanoVDBType {
  static uint getGridType();
  static float read(pnanovdb_buf_t buf, pnanovdb_address_t address,
                    vec3i ijk, uint level);
};

struct NanoVDBFloat : INanoVDBType {
  static uint getGridType() { return PNANOVDB_GRID_TYPE_FLOAT; }
  static float read(pnanovdb_buf_t buf, pnanovdb_address_t address,
                    vec3i ijk, uint level)
  { return pnanovdb_read_float(buf,address); }
};

#define DEFINE_NANOVDB_TYPE(typeName,gridType,readFct)                  \
  struct typeName : INanoVDBType {                                      \
    static uint getGridType() { return gridType; }                      \
    static float read(pnanovdb_buf_t buf, pnanovdb_address_t address,   \
                      vec3i ijk, uint level)                            \
    { return readFct(buf,address,ijk,level); }                          \
  }
DEFINE_NANOVDB_TYPE(NanoVDBFp4, PNANOVDB_GRID_TYPE_FP4, pnanovdb_root_fp4_read_float);
DEFINE_NANOVDB_TYPE(NanoVDBFp8, PNANOVDB_GRID_TYPE_FP8, pnanovdb_root_fp8_read_float);
DEFINE_NANOVDB_TYPE(NanoVDBFp16,PNANOVDB_GRID_TYPE_FP16,pnanovdb_root_fp16_read_float);
DEFINE_NANOVDB_TYPE(NanoVDBFpN, PNANOVDB_GRID_TYPE_FPN, pnanovdb_root_fpn_read_float);

/*! reads values, and caches the nodes it goes through */
struct NanoVDBAccessor<BuildType : INanoVDBType> {
  pnanovdb_buf_t          buf;
  pnanovdb_readaccessor_t accessor;

  static This create(uint *grid)
  {
    This a;
    a.buf.data = grid;
    pnanovdb_grid_handle_t gridHandle;
    gridHandle.address = pnanovdb_address_null();
    const pnanovdb_tree_handle_t tree
      = pnanovdb_grid_get_tree(a.buf,gridHandle);
    pnanovdb_readaccessor_init(a.accessor,
                               pnanovdb_tree_get_root(a.buf,tree));
    return a;
  }

  [mutating] float getValue(vec3i ijk)
  {
    uint level = 0;
    const pnanovdb_address_t address
      = pnanovdb_readaccessor_get_value_address_and_level
      (BuildType.getGridType(),buf,accessor,ijk,level);
    return BuildType.read(buf,address,ijk,level);
  }
};

pnanovdb_map_handle_t getMap(pnanovdb_buf_t buf)
{
  pnanovdb_grid_handle_t grid;
  grid.address = pnanovdb_address_null();
  return pnanovdb_grid_get_map(buf,grid);
}

/*! NanoVDBData::DD */
struct NanoVDBData {
  /*! SpatialField::DD */
  box3f worldBounds;
  vec3f voxelSize;
  vec3i gridSize;
  vec3i indexLower;
  vec3i indexUpper;
  uint  gridType;
  uint *gridData;
};

/*! NanoVDBDataSampler<T>::DD */
struct NanoVDBSampler<BuildType : INanoVDBType> : ISampler {
  uint *grid;
  vec3i indexLower;
  vec3i indexUpper;
  /*! a BNTextureFilterMode */
  int   filterMode;
  int   _pad;

  /*! MUST match BN_TEXTURE_NEAREST */
  static const int FILTER_NEAREST = 0;

  float sample(vec3f P)
  {
    pnanovdb_buf_t buf;
    buf.data = grid;
    const pnanovdb_map_handle_t map = getMap(buf);
    vec3f rel;
    [ForceUnroll]
    for (int i=0;i<3;i++)
      rel[i] = P[i] - pnanovdb_map_get_vecf(buf,map,uint(i));

    // NanoVDB's worldBBox max is computed as map(indexBBox.max + 1), i.e. the
    // upper corner of the last voxel, not its center. So worldToIndexF maps
    // a world position to the voxel's lower-left corner index. We subtract 0.5
    // to shift into voxel-center index coordinates for correct trilinear
    // sampling.
    //
    // Also clamp to the valid voxel range, so boundary rays extrapolate the
    // outermost voxel value rather than blending with the background
    // (inactive) value.
    vec3i base;
    vec3f f;
    [ForceUnroll]
    for (int i=0;i<3;i++) {
      const float m0 = pnanovdb_map_get_invmatf(buf,map,uint(3*i+0));
      const float m1 = pnanovdb_map_get_invmatf(buf,map,uint(3*i+1));
      const float m2 = pnanovdb_map_get_invmatf(buf,map,uint(3*i+2));
      const float indexPos
        = fma(rel.x,m0,fma(rel.y,m1,rel.z*m2)) - .5f;
      if (!(indexPos > float(indexLower[i]))) {
        base[i] = indexLower[i];
        f[i]    = 0.f;
      } else if (indexPos >= float(indexUpper[i])) {
        base[i] = indexUpper[i];
        f[i]    = 0.f;
      } else {
        // (clamp again because large ints aren't exact as floats)
        base[i] = clamp(int(floor(indexPos)),indexLower[i],indexUpper[i]);
        f[i]    = indexPos - floor(indexPos);
      }
    }
    const vec3i next = min(base+1,max(base,indexUpper));

    NanoVDBAccessor<BuildType> acc
      = NanoVDBAccessor<BuildType>.create(grid);
    if (filterMode == FILTER_NEAREST)
      return acc.getValue(vec3i(f.x < .5f ? base.x : next.x,
                                f.y < .5f ? base.y : next.y,
                                f.z < .5f ? base.z : next.z));

    const float v000 = acc.getValue(vec3i(base.x,base.y,base.z));
    const float v100 = acc.getValue(vec3i(next.x,base.y,base.z));
    const float v010 = acc.getValue(vec3i(base.x,next.y,base.z));
    const float v110 = acc.getValue(vec3i(next.x,next.y,base.z));
    const float v001 = acc.getValue(vec3i(base.x,base.y,next.z));
    const float v101 = acc.getValue(vec3i(next.x,base.y,next.z));
    const float v011 = acc.getValue(vec3i(base.x,next.y,next.z));
    const float v111 = acc.getValue(vec3i(next.x,next.y,next.z));

    const float v00 = v000 + f.x * (v100 - v000);
    const float v10 = v010 + f.x * (v110 - v010);
    const float v01 = v001 + f.x * (v101 - v001);
    const float v11 = v011 + f.x * (v111 - v011);
    const float v0 = v00 + f.y * (v10 - v00);
    const float v1 = v01 + f.y * (v11 - v01);
    return v0 + f.z * (v1 - v0);
  }
};
