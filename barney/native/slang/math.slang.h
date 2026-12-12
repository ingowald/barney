// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

/*! \file native/slang/math.slang.h Slang equivalent of what is in
    native/common/{math,random,half,barney-common}.h. Random number
    generation is bit-for-bit the same as in C++, so all backends use
    the same samples */

#include "rtcore/vulkan/slang/common.slang.h"

#define ONE_PI (M_PI)
#define TWO_PI (2.f*ONE_PI)
#define FOUR_PI (4.f*ONE_PI)
#define ONE_OVER_PI (1.f/ONE_PI)
#define ONE_OVER_TWO_PI (1.f/TWO_PI)
#define ONE_OVER_FOUR_PI (1.f/FOUR_PI)

float sqr(float f) { return f*f; }
float cos2sin(float f) { return sqrt(max(0.f,1.f-sqr(f))); }
float safeDiv(float a, float b) { return (b==0.f)?0.f:(a/b); }
float lerp_l(float f, float a, float b) { return (1.f-f)*a+f*b; }
vec3f lerp_l(vec3f f, vec3f a, vec3f b) { return (1.f-f)*a+f*b; }
vec3f lerp_l(vec3f f, box3f box) { return lerp_l(f,box.lower,box.upper); }
bool  all_zero(vec3f v) { return v.x == 0.f && v.y == 0.f && v.z == 0.f; }

uint make_8bit(float f) { return uint(min(255,max(0,int(f*256.f)))); }
uint make_rgba(vec4f color)
{
  return (make_8bit(color.x) <<  0)
    +    (make_8bit(color.y) <<  8)
    +    (make_8bit(color.z) << 16)
    +    (make_8bit(color.w) << 24);
}

float linear_to_srgb(float x)
{
  return (x <= 0.0031308f) ? 12.92f*x : (1.055f*pow(x,1.f/2.4f)-0.055f);
}
vec3f linear_to_srgb(vec3f v)
{ return vec3f(linear_to_srgb(v.x),linear_to_srgb(v.y),linear_to_srgb(v.z)); }
/*! converts only the rgb channels, not alpha */
vec4f linear_to_srgb(vec4f v) { return vec4f(linear_to_srgb(v.xyz),v.w); }

float luminance(vec3f c)
{ return 0.212671f*c.x + 0.715160f*c.y + 0.072169f*c.z; }

vec3f reflectVector(vec3f v, vec3f n) { return v - (2.f*dot(v,n))*n; }

vec3f refractVector(vec3f v, vec3f n, float eta)
{
  const float dotValue = dot(n,v);
  const float k = 1.f-eta*eta*(1.f-dotValue*dotValue);
  return (k >= 0.f)
    ? (eta*v - (eta*dotValue + sqrt(k))*n)
    : vec3f(0.f);
}

/*! normalizes v, but leaves zero vectors as is */
vec3f safeNormalize(vec3f v)
{ return dot(v,v) > 0.f ? normalize(v) : v; }

/*! same as owl::common::frame(N) */
linear3f frame(vec3f N)
{
  const vec3f dx0 = cross(vec3f(1.f,0.f,0.f),N);
  const vec3f dx1 = cross(vec3f(0.f,1.f,0.f),N);
  linear3f f;
  f.vx = normalize(dot(dx0,dx0) > dot(dx1,dx1) ? dx0 : dx1);
  f.vy = normalize(cross(N,f.vx));
  f.vz = N;
  return f;
}
/*! same as xfmVector(l.transposed(),v) */
vec3f xfmVectorTransposed(linear3f l, vec3f v)
{ return vec3f(dot(l.vx,v),dot(l.vy,v),dot(l.vz,v)); }

// ------------------------------------------------------------------
// half precision values. we always store those in pairs, as a uint
// ------------------------------------------------------------------
uint  packHalf2(float a, float b)
{ return f32tof16(a) | (f32tof16(b) << 16); }
float unpackHalfLo(uint bits) { return f16tof32(bits & 0xffff); }
float unpackHalfHi(uint bits) { return f16tof32(bits >> 16); }

// ------------------------------------------------------------------
// random numbers
// ------------------------------------------------------------------
static const uint64_t RNG_INITIAL_STATE = 0xcafef00dd15ea5e5ULL;

struct RNGSeed {
  uint64_t state;

  [mutating] uint next()
  {
    uint64_t x = state;
    const uint count = uint(x >> 61);
    state = x * 6364136223846793005ULL;
    x ^= (x >> 22);
    return uint(x >> (22 + count));
  }
  [mutating] uint next(uint64_t hash)
  {
    state += hash;
    return next();
  }
  [mutating] void seed(uint a, uint b)
  {
    state ^= uint64_t(2*a+1);
    next();
    state ^= uint64_t(2*b);
    next();
  }
};

/*! same as 'Random2' in C++ */
struct Random {
  RNGSeed rng;

  static Random create(uint a, uint b)
  {
    Random r;
    r.rng.state = RNG_INITIAL_STATE;
    r.rng.seed(a,b);
    return r;
  }
  static Random create(inout RNGSeed seed, uint64_t b)
  {
    Random r;
    r.rng = seed;
    seed.next();
    r.rng.next(b != 0 ? b : uint64_t(290374));
    return r;
  }
  /*! next random number, in [0,1) */
  [mutating] float get()
  { return (rng.next() & 0x00FFFFFFu) * (1.f / 16777216.f); }
};

uint64_t hash(uint v)
{ return 0xcbf29ce484222325ULL ^ (0x100000001b3ULL * uint64_t(v)); }
uint64_t hashNext(uint64_t h, uint v)
{ return (h * 0x100000001b3ULL) ^ uint64_t(v); }
uint64_t hash(uint v0, uint v1)
{ return hashNext(hash(v0),v1); }
uint64_t hash(uint v0, uint v1, uint v2)
{ return hashNext(hash(v0,v1),v2); }
uint64_t hash(uint v0, uint v1, uint v2, uint v3)
{ return hashNext(hash(v0,v1,v2),v3); }
uint64_t hash(uint v0, uint v1, uint v2, uint v3, uint v4)
{ return hashNext(hash(v0,v1,v2,v3),v4); }

uint2 pcg(uint2 v)
{
  v = v * 1664525u + 1013904223u;
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v = v ^ (v >> 16u);
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v = v ^ (v >> 16u);
  return v;
}

/*! same as owl::common::LCG<4> */
struct LCG4 {
  uint state;
  static LCG4 create(uint val0, uint val1)
  {
    uint v0 = val0, v1 = val1, s0 = 0;
    for (int n=0;n<4;n++) {
      s0 += 0x9e3779b9u;
      v0 += ((v1<<4)+0xa341316cu)^(v1+s0)^((v1>>5)+0xc8013ea4u);
      v1 += ((v0<<4)+0xad90777du)^(v0+s0)^((v0>>5)+0x7e95761eu);
    }
    LCG4 rng;
    rng.state = v0;
    return rng;
  }
  [mutating] float get()
  {
    state = 1664525u * state + 1013904223u;
    return (state & 0x00FFFFFFu) / 16777216.f;
  }
};

// ------------------------------------------------------------------
// sampling
// ------------------------------------------------------------------

/*! spherical coordinates for unit direction v (theta = polar angle
    from +Z) */
float sphericalTheta(vec3f v) { return acos(clamp(v.z,-1.f,1.f)); }
float sphericalPhi(vec3f v)
{
  const float p = atan2(v.y,v.x);
  return (p < 0.f) ? (p + 2.f*M_PI) : p;
}

vec3f cosineSampleHemisphere(vec2f s)
{
  const float phi = TWO_PI * s.x;
  const float cosTheta = sqrt(s.y);
  const float sinTheta = sqrt(1.f - s.y);
  return vec3f(cos(phi)*sinTheta,sin(phi)*sinTheta,cosTheta);
}

vec3f randomDirection(inout Random rng)
{
  while (true) {
    vec3f v;
    v.x = 1.f-2.f*rng.get();
    v.y = 1.f-2.f*rng.get();
    v.z = 1.f-2.f*rng.get();
    if (dot(v,v) <= 1.f)
      return normalize(v);
  }
}

// ------------------------------------------------------------------
// ray-box intersection
// ------------------------------------------------------------------
bool boxTest(vec3f org, vec3f dir, inout float t0, inout float t1, box3f box)
{
  const vec3f t_lo = (box.lower - org) * rcp(dir);
  const vec3f t_hi = (box.upper - org) * rcp(dir);
  t0 = max(t0,reduce_max(min(t_lo,t_hi)));
  t1 = min(t1,reduce_min(max(t_lo,t_hi)));
  return t0 <= t1;
}
