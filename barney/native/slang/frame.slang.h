// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

/*! \file native/slang/frame.slang.h Slang equivalent of the device data
    in native/Camera.h and native/fb/TiledFB.h; structs MUST have the
    same memory layout as their C++ counterparts */

#include "native/slang/math.slang.h"

/*! MUST match Camera::Type */
static const int CAMERA_UNDEFINED       = 0;
static const int CAMERA_PERSPECTIVE     = 1;
static const int CAMERA_ORTHOGRAPHIC    = 2;
static const int CAMERA_OMNIDIRECTIONAL = 3;

struct PerspectiveCamera {
  vec3f dir_00;
  vec3f dir_du;
  vec3f dir_dv;
  vec3f lens_00;
  float apertureRadius;
  float focusDistance;
  float nearClip;
  float aspect;
};
struct OrthographicCamera {
  vec3f org_00;
  vec3f org_du;
  vec3f org_dv;
  vec3f dir;
  float height;
  float aspect;
};

/*! Camera::DD */
struct Camera {
  int     type;
  vec4f   imageRegion;
  uint8_t haveMotionMatrices;
  float   currViewProj[16];
  float   prevViewProj[16];
  /*! in C++ this is a union of all camera types; this is the largest of
      those, see below for how to get to the others */
  PerspectiveCamera perspective;

  OrthographicCamera getOrthographic()
  {
    OrthographicCamera c;
    c.org_00 = perspective.dir_00;
    c.org_du = perspective.dir_du;
    c.org_dv = perspective.dir_dv;
    c.dir    = perspective.lens_00;
    c.height = perspective.apertureRadius;
    c.aspect = perspective.focusDistance;
    return c;
  }
  affine3f getOmniToWorld()
  {
    affine3f xfm;
    xfm.l.vx = perspective.dir_00;
    xfm.l.vy = perspective.dir_du;
    xfm.l.vz = perspective.dir_dv;
    xfm.p    = perspective.lens_00;
    return xfm;
  }
};

/*! both MUST match native/fb/TiledFB.h */
static const int tileSize      = 32;
static const int pixelsPerTile = tileSize*tileSize;

/*! floats get stored as their bit pattern */
struct AuxChannelTile { uint ui[pixelsPerTile]; };

struct MotionChannelTile { vec2f mv[pixelsPerTile]; };

struct AccumTile {
  vec4f accum[pixelsPerTile];
  vec3f normal[pixelsPerTile];
};

struct AuxTiles {
  AuxChannelTile    *depth;
  AuxChannelTile    *primID;
  AuxChannelTile    *instID;
  AuxChannelTile    *objID;
  MotionChannelTile *motion;
};

struct TileDesc { vec2i lower; };
