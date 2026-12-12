// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/volume.slang.h Macro-cell grids, transfer
    functions, volumes, and iso-surfaces. All structs in here MUST match
    the respective C++ types in native/volume/ and
    native/geometry/IsoSurface.h. What are templates over a SFSampler in
    C++ are generics over a ISampler in here */

#include "native/slang/geometries.slang.h"

/*! something that can sample a scalar field; returns NaN if there is no
    value at that position */
interface ISampler {
  float sample(vec3f P);
};

/*! MCGrid::DD */
struct MCGrid {
  range1f *scalarRanges;
  vec3i    dims;
  vec3f    gridOrigin;
  vec3f    gridSpacing;
  int      _pad;

  int numCells() { return dims.x*dims.y*dims.z; }
  int linearID(vec3i cellID)
  { return cellID.x+dims.x*(cellID.y+dims.y*cellID.z); }
  vec3i cellID(int linearID)
  {
    return vec3i(linearID % dims.x,
                 (linearID / dims.x) % dims.y,
                 linearID / (dims.x*dims.y));
  }
};

/*! MajorantsGrid::DD */
struct MajorantsGrid {
  MCGrid grid;
  float *majorants;
};

/*! TransferFunction::DD */
struct TransferFunction {
  vec4f  *values;
  range1f domain;
  float   baseDensity;
  int     numValues;

  /*! index of first of the two values that given position (in array
      space) is between */
  int cellOf(float f) { return max(0,min(int(f),numValues-2)); }
  /*! position of given scalar in the array of values */
  float toArraySpace(float s)
  { return clamp((s-domain.lower)/domain.span(),0.f,1.f) * (numValues-1); }

  /*! maps given scalar through this transfer function, and returns
      opacity-times-density value for that scalar. scalars outside the
      specified domain get mapped to the boundary values; values inside
      the domain get linearly interpolated from the array of values.
      Mind: 'w' component of returned value is a *density*, not a
      alpha-opacity! */
  vec4f map(float s)
  {
    float f = toArraySpace(s);
    const int idx = cellOf(f);
    f -= idx;
    vec4f r
      = (1.f-f) * values[idx]
      +      f  * values[min(idx+1,numValues-1)];
    r.w *= baseDensity;
    return r;
  }

  /*! compute the majorant (max opacity times baseDensity) for
      given range of scalar values */
  float majorant(range1f r)
  {
    if (r.lower > r.upper) return 0.f;
    const float f_lo = toArraySpace(r.lower);
    const float f_hi = toArraySpace(r.upper);
    const int idx_lo = cellOf(f_lo);
    const int idx_hi = cellOf(f_hi);
    float m = max(0.f,max(opacityAt(idx_lo,f_lo-idx_lo),
                          opacityAt(idx_hi,f_hi-idx_hi)));
    for (int i=idx_lo+1;i<=idx_hi;i++)
      m = max(m,values[i].w);
    return m * baseDensity;
  }
  float opacityAt(int idx, float f)
  {
    return (1.f-f) * values[idx].w
      +         f  * values[min(idx+1,numValues-1)].w;
  }
};

/*! Volume::DD<SFSampler> */
struct Volume<Sampler_t : ISampler> {
  /*! SpatialField::DD */
  box3f            worldBounds;
  Sampler_t        sfSampler;
  TransferFunction xf;
  TransferFunction emissionXf;
  int              emissionXfActive;
  /*! PrincipledVolumeParams::DD */
  int              principledEnabled;
  float            principledEmissionStrength;
  float            anisotropy;
  float            scatteringAlbedo;
  int              userID;

  vec4f sampleAndMap(vec3f P)
  {
    const float f = sfSampler.sample(P);
    if (isNaN(f)) return vec4f(0.f);
    return xf.map(f);
  }

  /*! Radiance added at a real collision. The emission transfer function
      independently controls emission color and mask. */
  vec3f collisionEmission(vec3f P)
  {
    if (principledEnabled == 0
        || principledEmissionStrength <= 0.f
        || emissionXfActive == 0)
      return vec3f(0.f);
    const vec4f e = emissionXf.map(sfSampler.sample(P));
    if (e.w <= 0.f)
      return vec3f(0.f);
    return principledEmissionStrength * e.w * e.xyz;
  }
};

/*! IsoSurface::DD<SFSampler> */
struct IsoSurface<Sampler_t : ISampler> {
  Geometry  geometry;
  float     isoValue;
  float    *isoValues;
  int       numIsoValues;
  /*! SpatialField::DD */
  box3f     worldBounds;
  Sampler_t sfSampler;
};

/*! MCVolumeAccel<SFSampler>::DD */
struct MCVolume<Sampler_t : ISampler> {
  Volume<Sampler_t> volume;
  MajorantsGrid     mcGrid;
};

/*! MCIsoSurfaceAccel<SFSampler>::DD */
struct MCIsoSurface<Sampler_t : ISampler> {
  IsoSurface<Sampler_t> isoSurface;
  MCGrid                mcGrid;
};

// ------------------------------------------------------------------

/*! dda traversal of a grid of given size, with cells of size 1. This is
    the same as dda3() in native/volume/DDA.h, but using an iterator
    rather than a lambda:

    for (DDA3 dda = DDA3.create(org,dir,tMax,size);dda.valid;dda.next())
      { ... dda.cell, dda.t0, dda.t1 ... } */
struct DDA3 {
  /*! whether there (still) is a current cell */
  bool  valid;
  /*! the current cell, and the ray interval that overlaps it */
  vec3i cell;
  float t0, t1;

  vec3f t_next, t_step;
  vec3i stop, cell_delta;
  float ray_t0;
  float tMax;

  static DDA3 create(vec3f org, vec3f dir, float tMax, vec3i gridSize)
  {
    DDA3 dda = {};
    const vec3f f_size  = vec3f(gridSize);
    const vec3f rcp_dir = rcp(dir);
    const vec3f t_lo = (vec3f(0.f) - org) * rcp_dir;
    const vec3f t_hi = (f_size     - org) * rcp_dir;
    vec3f t_nr = min(t_lo,t_hi);
    vec3f t_fr = max(t_lo,t_hi);
    [ForceUnroll]
    for (int d=0;d<3;d++)
      if (dir[d] == 0.f) {
        if (org[d] < 0.f || org[d] > f_size[d])
          // ray passes by the volume ...
          return dda;
        t_nr[d] = -BARNEY_INF;
        t_fr[d] = +BARNEY_INF;
      }

    dda.tMax   = tMax;
    dda.ray_t0 = max(0.f,max(max(t_nr.x,t_nr.y),t_nr.z));
    const float ray_t1 = min(tMax,min(min(t_fr.x,t_fr.y),t_fr.z));
    if (!(dda.ray_t0 <= ray_t1))
      // no overlap with volume
      return dda;

    // compute first cell that ray is in:
    const vec3f org_in_volume = org + dda.ray_t0 * dir;
    const vec3f f_cell
      = max(vec3f(0.f),min(f_size-1.f,floor(org_in_volume)));
    dda.cell   = vec3i(f_cell);
    dda.t_step = abs(rcp_dir);
    [ForceUnroll]
    for (int d=0;d<3;d++) {
      const bool  fwd      = dir[d] > 0.f;
      const float cell_end = fwd ? f_cell[d]+1.f : f_cell[d];
      dda.t_next[d]
        = (dir[d] == 0.f)
        ? BARNEY_INF
        : (abs(cell_end - org_in_volume[d]) * dda.t_step[d]);
      dda.stop[d]       = fwd ? gridSize[d] : -1;
      dda.cell_delta[d] = fwd ? +1 : -1;
    }
    dda.valid = true;
    dda.setInterval(0.f);
    return dda;
  }

  float nextBoundary() { return min(min(t_next.x,t_next.y),t_next.z); }

  [mutating] void setInterval(float cellBegin)
  {
    t0 = ray_t0 + cellBegin;
    t1 = ray_t0 + min(nextBoundary(),tMax);
  }

  [mutating] void next()
  {
    const float t_closest = nextBoundary();
    [ForceUnroll]
    for (int d=0;d<3;d++)
      if (t_next[d] == t_closest) {
        t_next[d] += t_step[d];
        cell[d]   += cell_delta[d];
        if (cell[d] == stop[d]) {
          valid = false;
          return;
        }
      }
    setInterval(t_closest);
  }
};
