// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/umesh.slang.h Unstructured meshes; slang version
    of native/umesh/common/UMeshField.h and
    native/umesh/mc/UMeshCuBQLSampler.h */

#include "native/slang/cubql.slang.h"
#include "native/slang/elements.slang.h"
#include "native/slang/volume.slang.h"

/*! MUST match enums in UMeshField.h */
static const int ANARI_TET   = 0;
static const int ANARI_HEX   = 1;
static const int ANARI_PRISM = 2;
static const int ANARI_PYR   = 3;
static const int VTK_TET        = 10;
static const int VTK_HEX        = 12;
static const int VTK_PRISM      = 13;
static const int VTK_PYR        = 14;
static const int VTK_POLYHEDRON = 42;

/*! UMeshField::DD */
struct UMesh {
  /*! SpatialField::DD */
  box3f    worldBounds;
  vec3f   *vertices;
  float   *scalars;
  int     *indices;
  int     *cellOffsets;
  uint8_t *cellTypes;
  int      numCells;
  int      numVertices;
  int      numScalars;
  int      numIndices;
  uint8_t  scalarsArePerVertex;
  uint8_t  _pad[7];

  /*! which scalar to use for given vertex of given cell */
  int scalarIndex(int cellIdx, int vtxIdx)
  { return (scalarsArePerVertex != 0) ? vtxIdx : cellIdx; }
  bool isValidVertex(int vtxIdx)
  { return vtxIdx >= 0 && vtxIdx < numVertices; }
  bool isValidScalar(int scalarIdx)
  { return scalarIdx >= 0 && scalarIdx < numScalars; }

  /*! number of vertices, for those cell types that have a fixed number
      of those */
  static int numVerticesOf(int cellType)
  {
    switch (cellType) {
    case VTK_TET:
    case ANARI_TET:
      return 4;
    case VTK_PYR:
    case ANARI_PYR:
      return 5;
    case VTK_PRISM:
    case ANARI_PRISM:
      return 6;
    case VTK_HEX:
    case ANARI_HEX:
      return 8;
    default:
      return 0;
    }
  }

  /*! get vertices - with scalar in w - of a cell with given (fixed)
      number of vertices; returns false if connectivity is invalid */
  bool getVertices(int cellIdx, int count,
                   out vec4f V[MAX_ELEMENT_SIZE])
  {
    for (int i=0;i<MAX_ELEMENT_SIZE;i++) V[i] = vec4f(0.f);
    const int offset = cellOffsets[cellIdx];
    if (offset < 0 || uint(offset)+uint(count) > uint(numIndices))
      return false;
    for (int i=0;i<count;i++) {
      const int vtxIdx    = indices[offset+i];
      const int scalarIdx = scalarIndex(cellIdx,vtxIdx);
      if (!isValidVertex(vtxIdx) || !isValidScalar(scalarIdx))
        return false;
      V[i] = vec4f(vertices[vtxIdx],scalars[scalarIdx]);
    }
    return true;
  }
};

/*! VTK_POLYHEDRON face stream: numFaces, then per face (n, i0..i_{n-1}).
    All index reads stay within numIndices; faces/points capped; each
    vertex index is validated before any vertices[]/scalars[] load. */
struct FaceStreamReader {
  UMesh mesh;
  int   cellIdx;
  int   pos;
  int   numFaces;
  bool  ok;

  static const int kMaxFaces = 8192;
  static const int kMaxPtsPerFace = 1024;

  static FaceStreamReader create(UMesh mesh, int cellIdx)
  {
    FaceStreamReader s;
    s.mesh     = mesh;
    s.cellIdx  = cellIdx;
    s.pos      = mesh.cellOffsets[cellIdx];
    s.numFaces = 0;
    s.ok       = false;
    if (s.pos < 0 || s.pos >= mesh.numIndices)
      return s;
    s.numFaces = mesh.indices[s.pos++];
    if (s.numFaces <= 0 || s.numFaces > kMaxFaces)
      return s;
    s.ok = mesh.scalarsArePerVertex != 0 || mesh.isValidScalar(cellIdx);
    return s;
  }

  [mutating] bool faceBegin(out int numPts)
  {
    numPts = 0;
    if (!ok) return false;
    ok = false;
    if (pos >= mesh.numIndices)
      return false;
    numPts = mesh.indices[pos++];
    if (numPts < 3 || numPts > kMaxPtsPerFace)
      return false;
    if (uint(pos)+uint(numPts) > uint(mesh.numIndices))
      return false;
    ok = true;
    return true;
  }

  [mutating] bool readVertex(out vec3f pos3, out int scalarIdx)
  {
    pos3 = vec3f(0.f);
    scalarIdx = 0;
    if (!ok) return false;
    ok = false;
    if (pos >= mesh.numIndices)
      return false;
    const int vtxIdx = mesh.indices[pos++];
    if (!mesh.isValidVertex(vtxIdx))
      return false;
    scalarIdx = mesh.scalarIndex(cellIdx,vtxIdx);
    if (!mesh.isValidScalar(scalarIdx))
      return false;
    pos3 = mesh.vertices[vtxIdx];
    ok = true;
    return true;
  }
};

/*! bounding box, and scalar range in w. This is empty for cells that
    aren't valid */
box4f getCellBounds(UMesh mesh, int cellIdx)
{
  const int cellType = int(mesh.cellTypes[cellIdx]);
  box4f bounds = box4f();
  if (cellType == VTK_POLYHEDRON) {
    FaceStreamReader stream = FaceStreamReader.create(mesh,cellIdx);
    if (!stream.ok)
      return box4f();
    for (int f=0;f<stream.numFaces;f++) {
      int numPts;
      if (!stream.faceBegin(numPts))
        return box4f();
      for (int p=0;p<numPts;p++) {
        vec3f v;
        int   scalarIdx;
        if (!stream.readVertex(v,scalarIdx))
          return box4f();
        bounds.extend(vec4f(v,mesh.scalars[scalarIdx]));
      }
    }
    return bounds;
  }

  const int count = UMesh.numVerticesOf(cellType);
  vec4f V[MAX_ELEMENT_SIZE];
  if (count == 0 || !mesh.getVertices(cellIdx,count,V))
    return bounds;
  for (int i=0;i<count;i++)
    bounds.extend(V[i]);
  return bounds;
}

bool tetScalar(inout float value, UMesh mesh, int cellIdx, vec3f P)
{
  vec4f V[MAX_ELEMENT_SIZE];
  if (!mesh.getVertices(cellIdx,4,V)) return false;
  const float t3 = evalToImplicitPlane(P,V[0].xyz,V[1].xyz,V[2].xyz);
  if (t3 < 0.f) return false;
  const float t2 = evalToImplicitPlane(P,V[0].xyz,V[3].xyz,V[1].xyz);
  if (t2 < 0.f) return false;
  const float t1 = evalToImplicitPlane(P,V[0].xyz,V[2].xyz,V[3].xyz);
  if (t1 < 0.f) return false;
  const float t0 = evalToImplicitPlane(P,V[1].xyz,V[3].xyz,V[2].xyz);
  if (t0 < 0.f) return false;

  if (mesh.scalarsArePerVertex != 0) {
    const float scale = 1.f/(t0+t1+t2+t3);
    value = scale * (t0*V[0].w + t1*V[1].w + t2*V[2].w + t3*V[3].w);
  } else
    value = V[0].w;
  return true;
}

bool elementScalar<Element : IElement>(inout float value,
                                       UMesh mesh, int cellIdx, vec3f P,
                                       float determinantTolerance)
{
  vec4f V[MAX_ELEMENT_SIZE];
  if (!mesh.getVertices(cellIdx,Element.numVertices(),V)) return false;
  return intersectElement<Element>(value,P,V,determinantTolerance);
}

bool hexScalar(inout float value, UMesh mesh, int cellIdx, vec3f P)
{
  vec4f V[MAX_ELEMENT_SIZE];
  if (!mesh.getVertices(cellIdx,8,V)) return false;
  box3f bounds = box3f();
  for (int i=0;i<8;i++) bounds.extend(V[i].xyz);
  return intersectElement<Hexahedron>(value,P,V,1e-10f*length(bounds.size()));
}

/*! whether a ray in direction +X, starting at P, hits given triangle */
bool crossesTriangle(vec3f P, vec3f a, vec3f b, vec3f c)
{
  // Moller-Trumbore ray-triangle intersection (ray: P + t*(1,0,0))
  const vec3f e1  = b - a;
  const vec3f e2  = c - a;
  const vec3f h   = vec3f(0.f,-e2.z,e2.y);
  const float det = dot(e1,h);
  if (abs(det) < 1e-12f) return false;
  const float inv_det = 1.f / det;
  const vec3f s = P - a;
  const float u = inv_det * dot(s,h);
  if (u < 0.f || u > 1.f) return false;
  const vec3f q = cross(s,e1);
  const float v = inv_det * q.x; // dot((1,0,0), q)
  if (v < 0.f || u + v > 1.f) return false;
  return inv_det * dot(e2,q) > 0.f;
}

/*! Containment uses +X ray parity over triangle fans; that matches
    convex, consistently oriented polyhedra (typical CFD meshes).
    Non-convex cells can classify inside/outside incorrectly. Per-vertex
    scalars use inverse-distance weights over face-stream corners. */
bool polyScalar(inout float value, UMesh mesh, int cellIdx, vec3f P)
{
  FaceStreamReader stream = FaceStreamReader.create(mesh,cellIdx);
  if (!stream.ok) return false;

  // ---- point-in-polyhedron via ray casting along +X ----
  int crossings = 0;
  for (int f=0;f<stream.numFaces;f++) {
    int numPts, scalarIdx;
    vec3f a, b, c;
    if (!stream.faceBegin(numPts)) return false;
    if (!stream.readVertex(a,scalarIdx)) return false;
    if (!stream.readVertex(b,scalarIdx)) return false;
    for (int t=0;t<numPts-2;t++) {
      if (!stream.readVertex(c,scalarIdx)) return false;
      if (crossesTriangle(P,a,b,c)) crossings++;
      b = c;
    }
  }
  if ((crossings & 1) == 0)
    return false;

  // ---- scalar evaluation ----
  if (mesh.scalarsArePerVertex == 0) {
    value = mesh.scalars[cellIdx];
    return true;
  }

  stream = FaceStreamReader.create(mesh,cellIdx);
  float weightSum = 0.f;
  float valueSum  = 0.f;
  for (int f=0;f<stream.numFaces;f++) {
    int numPts;
    if (!stream.faceBegin(numPts)) return false;
    for (int p=0;p<numPts;p++) {
      vec3f v;
      int   scalarIdx;
      if (!stream.readVertex(v,scalarIdx)) return false;
      const float w = 1.f / max(dot(v-P,v-P),1e-20f);
      weightSum += w;
      valueSum  += w * mesh.scalars[scalarIdx];
    }
  }
  if (weightSum <= 0.f)
    return false;
  value = valueSum / weightSum;
  return true;
}

/*! compute scalar of given umesh element at point P, and return that
    in 'value'. returns true if P is inside the element, false if
    outside (in which case value is not changed) */
bool eltScalar(inout float value, UMesh mesh, int cellIdx, vec3f P)
{
  switch (int(mesh.cellTypes[cellIdx])) {
  case ANARI_TET:
  case VTK_TET:
    return tetScalar(value,mesh,cellIdx,P);
  case ANARI_PYR:
  case VTK_PYR:
    return elementScalar<Pyramid>(value,mesh,cellIdx,P,1e-6f);
  case ANARI_PRISM:
  case VTK_PRISM:
    return elementScalar<Prism>(value,mesh,cellIdx,P,1e-6f);
  case ANARI_HEX:
  case VTK_HEX:
    return hexScalar(value,mesh,cellIdx,P);
  case VTK_POLYHEDRON:
    return polyScalar(value,mesh,cellIdx,P);
  }
  return false;
}

struct UMeshVisitor : IPrimVisitor {
  UMesh mesh;
  vec3f P;
  float value;

  [mutating] bool visit(int primID)
  { return !eltScalar(value,mesh,primID,P); }
};

/*! UMeshCuBQLSampler::DD */
struct UMeshSampler : ISampler {
  UMesh     mesh;
  BinaryBVH bvh;

  float sample(vec3f P)
  {
    UMeshVisitor visitor;
    visitor.mesh  = mesh;
    visitor.P     = P;
    visitor.value = BARNEY_NAN;
    bvh.forEachPrim(P,visitor);
    return visitor.value;
  }
};
