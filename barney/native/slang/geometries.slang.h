// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/geometries.slang.h Device data of all our
    surface geometry types; MUST match the respective C++ types in
    native/geometry/ */

#include "native/slang/world.slang.h"

/*! Geometry::DD */
struct Geometry {
  GeometryAttributes attributes;
  int userID;
  int materialID;
};

/*! Triangles::DD */
struct Triangles {
  Geometry geometry;
  vec3i   *indices;
  vec3f   *vertices;
};

/*! Spheres::DD */
struct Spheres {
  Geometry geometry;
  vec3f   *origins;
  float   *radii;
  vec3f   *colors;
  float    defaultRadius;
  int      _pad;
};

/*! Cylinders::DD */
struct Cylinders {
  Geometry geometry;
  vec3f   *vertices;
  vec2i   *indices;
  float   *radii;
};

/*! Capsules::DD */
struct Capsules {
  Geometry geometry;
  /*! position, and radius in w */
  vec4f   *vertices;
  vec2i   *indices;
};

/*! Cones::DD */
struct Cones {
  Geometry geometry;
  vec3f   *vertices;
  vec2i   *indices;
  float   *radii;
};
