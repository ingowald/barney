// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file rtcore/vulkan/slang/common.slang.h Types and helpers that
    barney's C++ code gets from owl::common, so slang code can look
    similar to the C++/CUDA code it was ported from */

typedef float2   vec2f;
typedef float3   vec3f;
typedef float4   vec4f;
typedef int2     vec2i;
typedef int3     vec3i;
typedef int4     vec4i;
typedef uint3    vec3ui;

#define M_PI 3.14159265358979323846f

static const float BARNEY_INF = asfloat(0x7f800000u);
static const float BARNEY_NAN = asfloat(0x7fc00000u);

/*! every device program (of any kind) HAS to call this: it tells the
    driver that we do use infinities. Without that drivers may - and
    NVIDIA's do - assume that those never happen, upon which a shadow
    ray of length 'BARNEY_INF*(1.f-eps)' has an undefined length.
    Slang has names for neither of those two values:
    - 4466 is the capability  SignedZeroInfNanPreserve
    - 4461 is the execution mode of same name, for 32-bit floats
    The '0' is a dummy, slang replaces that with the entry point. */
void rtcEnableInfAndNan()
{
  spirv_asm {
    OpExtension "SPV_KHR_float_controls";
    OpCapability 4466;
    OpExecutionMode 0 4461 32
  };
}

struct range1f {
  float lower, upper;

  __init() { lower = +BARNEY_INF; upper = -BARNEY_INF; }
  __init(float lower, float upper) { this.lower = lower; this.upper = upper; }
  float center() { return .5f*(lower+upper); }
  float span()   { return upper-lower; }
  bool  empty()  { return upper < lower; }
  bool  contains(float f) { return f >= lower && f <= upper; }
  [mutating] void extend(float f) { lower = min(lower,f); upper = max(upper,f); }
  [mutating] void extend(range1f r)
  { lower = min(lower,r.lower); upper = max(upper,r.upper); }
};

struct box3f {
  vec3f lower, upper;

  __init() { lower = vec3f(+BARNEY_INF); upper = vec3f(-BARNEY_INF); }
  __init(vec3f lower, vec3f upper) { this.lower = lower; this.upper = upper; }
  vec3f size()   { return upper-lower; }
  vec3f center() { return .5f*(lower+upper); }
  bool  empty()  { return any(upper < lower); }
  bool  contains(vec3f v) { return all(v >= lower) && all(v <= upper); }
  [mutating] void extend(vec3f v) { lower = min(lower,v); upper = max(upper,v); }
  [mutating] void extend(box3f b)
  { lower = min(lower,b.lower); upper = max(upper,b.upper); }
};

struct box4f {
  vec4f lower, upper;

  __init() { lower = vec4f(+BARNEY_INF); upper = vec4f(-BARNEY_INF); }
  __init(vec4f lower, vec4f upper) { this.lower = lower; this.upper = upper; }
  bool  empty()  { return any(upper < lower); }
  [mutating] void extend(vec4f v) { lower = min(lower,v); upper = max(upper,v); }
  [mutating] void extend(box4f b)
  { lower = min(lower,b.lower); upper = max(upper,b.upper); }
};

struct box3i { vec3i lower, upper; };

vec3f getPos(vec4f v)     { return v.xyz; }
box3f getBox(box4f bb)    { return box3f(bb.lower.xyz,bb.upper.xyz); }
range1f getRange(box4f b) { return range1f(b.lower.w,b.upper.w); }

/*! same as owl::common::LinearSpace3f: vx/vy/vz are the *columns* */
struct linear3f {
  vec3f vx, vy, vz;
};
struct affine3f {
  linear3f l;
  vec3f    p;
};

vec3f xfmVector(linear3f l, vec3f v) { return v.x*l.vx + v.y*l.vy + v.z*l.vz; }
vec3f xfmVector(affine3f a, vec3f v) { return xfmVector(a.l,v); }
vec3f xfmPoint(affine3f a, vec3f v)  { return xfmVector(a.l,v) + a.p; }
float det(linear3f l) { return dot(l.vx,cross(l.vy,l.vz)); }

vec3f rcp(vec3f v) { return 1.f/v; }
float rcp(float f) { return 1.f/f; }
float reduce_max(vec3f v) { return max(v.x,max(v.y,v.z)); }
float reduce_min(vec3f v) { return min(v.x,min(v.y,v.z)); }
float reduce_max(vec4f v) { return max(max(v.x,v.y),max(v.z,v.w)); }

int divRoundUp(int a, int b)   { return (a+b-1)/b; }

/*! std::isnan and friends; slang's own isnan() is allowed to be
    optimized away */
bool isNaN(float f)
{ return (asuint(f) & 0x7fffffffu) > 0x7f800000u; }
bool isInf(float f)
{ return (asuint(f) & 0x7fffffffu) == 0x7f800000u; }
bool isFinite(float f)
{ return (asuint(f) & 0x7f800000u) != 0x7f800000u; }
