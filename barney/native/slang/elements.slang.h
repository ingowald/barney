// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/elements.slang.h Interpolation in unstructured
    mesh elements; slang version of
    native/umesh/common/ElementIntersection.h */

#include "rtcore/vulkan/slang/common.slang.h"

/*! evaluate (relative) distance of point P to the implicit plane
    defined by points A,B,C. distance is not normalized */
float evalToImplicitPlane(vec3f P, vec3f a, vec3f b, vec3f c)
{ return dot(P-a,cross(b-a,c-a)); }

static const int MAX_ELEMENT_SIZE = 8;

/*! an element type whose vertices get interpolated with given weights,
    where those depend on the position in the element's 'parametric'
    space */
interface IElement {
  static int numVertices();
  /*! vertex weights, for given parametric coordinates */
  static void weights(vec3f p, out float w[MAX_ELEMENT_SIZE]);
  /*! derivatives of those weights */
  static void derivs(vec3f p, out vec3f d[MAX_ELEMENT_SIZE]);
  /*! for points that are known to be in the unit cube */
  static bool contains(vec3f p, float upperLimit);
};

struct Pyramid : IElement {
  static int numVertices() { return 5; }
  static void weights(vec3f p, out float w[MAX_ELEMENT_SIZE])
  {
    const vec3f m = 1.f-p;
    w[0] = m.x * m.y * m.z;
    w[1] = p.x * m.y * m.z;
    w[2] = p.x * p.y * m.z;
    w[3] = m.x * p.y * m.z;
    w[4] = p.z;
    w[5] = w[6] = w[7] = 0.f;
  }
  static void derivs(vec3f p, out vec3f d[MAX_ELEMENT_SIZE])
  {
    const vec3f m = 1.f-p;
    d[0] = vec3f(-m.y*m.z,-m.x*m.z,-m.x*m.y);
    d[1] = vec3f( m.y*m.z,-p.x*m.z,-p.x*m.y);
    d[2] = vec3f( p.y*m.z, p.x*m.z,-p.x*p.y);
    d[3] = vec3f(-p.y*m.z, m.x*m.z,-m.x*p.y);
    d[4] = vec3f(0.f,0.f,1.f);
    d[5] = d[6] = d[7] = vec3f(0.f);
  }
  static bool contains(vec3f p, float upperLimit) { return true; }
};

struct Prism : IElement {
  static int numVertices() { return 6; }
  static void weights(vec3f p, out float w[MAX_ELEMENT_SIZE])
  {
    const float r = 1.f-p.x-p.y;
    const float m = 1.f-p.z;
    w[0] = r   * m;
    w[1] = p.x * m;
    w[2] = p.y * m;
    w[3] = r   * p.z;
    w[4] = p.x * p.z;
    w[5] = p.y * p.z;
    w[6] = w[7] = 0.f;
  }
  static void derivs(vec3f p, out vec3f d[MAX_ELEMENT_SIZE])
  {
    const float r = 1.f-p.x-p.y;
    const float m = 1.f-p.z;
    d[0] = vec3f(-m,  -m,  -r);
    d[1] = vec3f( m,   0.f,-p.x);
    d[2] = vec3f( 0.f, m,  -p.y);
    d[3] = vec3f(-p.z,-p.z, r);
    d[4] = vec3f( p.z, 0.f, p.x);
    d[5] = vec3f( 0.f, p.z, p.y);
    d[6] = d[7] = vec3f(0.f);
  }
  static bool contains(vec3f p, float upperLimit)
  { return p.x+p.y <= upperLimit; }
};

struct Hexahedron : IElement {
  static int numVertices() { return 8; }
  static void weights(vec3f p, out float w[MAX_ELEMENT_SIZE])
  {
    const vec3f m = 1.f-p;
    w[0] = m.x * m.y * m.z;
    w[1] = p.x * m.y * m.z;
    w[2] = p.x * p.y * m.z;
    w[3] = m.x * p.y * m.z;
    w[4] = m.x * m.y * p.z;
    w[5] = p.x * m.y * p.z;
    w[6] = p.x * p.y * p.z;
    w[7] = m.x * p.y * p.z;
  }
  static void derivs(vec3f p, out vec3f d[MAX_ELEMENT_SIZE])
  {
    const vec3f m = 1.f-p;
    d[0] = vec3f(-m.y*m.z,-m.x*m.z,-m.x*m.y);
    d[1] = vec3f( m.y*m.z,-p.x*m.z,-p.x*m.y);
    d[2] = vec3f( p.y*m.z, p.x*m.z,-p.x*p.y);
    d[3] = vec3f(-p.y*m.z, m.x*m.z,-m.x*p.y);
    d[4] = vec3f(-m.y*p.z,-m.x*p.z, m.x*m.y);
    d[5] = vec3f( m.y*p.z,-p.x*p.z, p.x*m.y);
    d[6] = vec3f( p.y*p.z, p.x*p.z, p.x*p.y);
    d[7] = vec3f(-p.y*p.z, m.x*p.z, m.x*p.y);
  }
  static bool contains(vec3f p, float upperLimit) { return true; }
};

/*! finds - through newton iteration - the parametric coordinates of
    point P in given element. Returns false if P isn't in that element,
    otherwise returns the interpolated .w value of the vertices */
bool intersectElement<Element : IElement>(inout float value,
                                          vec3f P,
                                          vec4f V[MAX_ELEMENT_SIZE],
                                          float determinantTolerance)
{
  const float diverged      = 1e6f;
  const int   maxIterations = 10;
  const float convergedEps  = 1e-4f;
  const float outsideEps    = 1e-6f;

  vec3f p = vec3f(.5f);
  float w[MAX_ELEMENT_SIZE];
  bool  converged = false;
  for (int iteration=0;iteration<maxIterations && !converged;iteration++) {
    vec3f d[MAX_ELEMENT_SIZE];
    Element.weights(p,w);
    Element.derivs(p,d);

    vec3f fcol = vec3f(0.f);
    vec3f rcol = vec3f(0.f);
    vec3f scol = vec3f(0.f);
    vec3f tcol = vec3f(0.f);
    for (int i=0;i<Element.numVertices();i++) {
      const vec3f pt = V[i].xyz;
      fcol += pt * w[i];
      rcol += pt * d[i].x;
      scol += pt * d[i].y;
      tcol += pt * d[i].z;
    }
    fcol -= P;

    const float det = dot(rcol,cross(scol,tcol));
    if (abs(det) < determinantTolerance)
      return false;

    const vec3f delta = vec3f(dot(fcol,cross(scol,tcol)),
                              dot(rcol,cross(fcol,tcol)),
                              dot(rcol,cross(scol,fcol))) / det;
    p -= delta;
    if (all(abs(delta) < convergedEps))
      converged = true;
    else if (any(abs(p) > diverged))
      return false;
  }
  if (!converged)
    return false;

  const float lowerLimit = 0.f - outsideEps;
  const float upperLimit = 1.f + outsideEps;
  if (!(all(p >= lowerLimit) && all(p <= upperLimit)
        && Element.contains(p,upperLimit)))
    return false;

  float sum = 0.f;
  for (int i=0;i<Element.numVertices();i++)
    sum += w[i] * V[i].w;
  value = sum;
  return true;
}
