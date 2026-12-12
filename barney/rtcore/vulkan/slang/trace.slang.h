// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file rtcore/vulkan/slang/trace.slang.h Slang equivalent of what the
    other backends have in TraceInterface.h

    Programs for a geometry type 'Foo' have to be called
    Foo_bounds/Foo_intersect (for user geometries), and
    Foo_anyHit/Foo_closestHit, see VulkanContext::getGeomType() */

#include "rtcore/vulkan/slang/common.slang.h"

/*! MUST match TraceLaunchConstants in VulkanContext.h */
struct TraceLaunchConstants {
  uint64_t launchParams;
  uint64_t pad[15];
};

/*! MUST match HitGroupRecord in VulkanContext.h */
struct HitGroupRecord {
  uint64_t programData;
  uint64_t pad[3];
};

/*! MUST match rtc::TraversableWorld in Group.h; this is what a
    rtc::AccelHandle points to */
struct TraversableWorld {
  uint64_t  traversable;
  int      *instIDs;
};
typedef TraversableWorld *AccelHandle;

/*! note we do not pass any data through the payload: the ray that a
    program operates on is uniquely identified by the launch index, and
    can thus be found through the launch params. (Passing pointers
    through the payload also makes some versions of NVIDIA's vulkan
    driver crash when building the pipeline) */
struct Payload {
  uint unused;
};

/*! we're not using those, either, but vulkan requires them */
struct RTCHitAttributes {
  float2 unused;
};

RaytracingAccelerationStructure toAccelStruct(uint64_t address)
{
  return spirv_asm {
    result: $$RaytracingAccelerationStructure
      = OpConvertUToAccelerationStructureKHR $address
  };
}

void traceRay(AccelHandle world, vec3f org, vec3f dir, float t0, float t1)
{
  RayDesc ray;
  ray.Origin    = org;
  ray.Direction = dir;
  ray.TMin      = t0;
  ray.TMax      = t1;
  Payload payload = {};
  TraceRay(toAccelStruct(world->traversable),
           /* ray flags */0,
           /* mask */0xff,
           /* ray type, num ray types, miss type */0,1,0,
           ray,payload);
}

int getLinearLaunchIndex()
{
  return int(DispatchRaysIndex().x
             + DispatchRaysIndex().y * DispatchRaysDimensions().x);
}

/*! index in list of instances that rtcore was created with, *not* the
    instance's actual ID */
int getRTCInstanceIndex() { return int(InstanceID()); }

vec3f transformNormalFromObjectToWorldSpace(vec3f v)
{ return mul(v,(float3x3)WorldToObject3x4()); }
vec3f transformPointFromObjectToWorldSpace(vec3f v)
{ return mul(ObjectToWorld3x4(),vec4f(v,1.f)); }
vec3f transformVectorFromObjectToWorldSpace(vec3f v)
{ return mul((float3x3)ObjectToWorld3x4(),v); }
vec3f transformNormalFromWorldToObjectSpace(vec3f v)
{ return mul(v,(float3x3)ObjectToWorld3x4()); }
vec3f transformPointFromWorldToObjectSpace(vec3f v)
{ return mul(WorldToObject3x4(),vec4f(v,1.f)); }
vec3f transformVectorFromWorldToObjectSpace(vec3f v)
{ return mul((float3x3)WorldToObject3x4(),v); }

/*! MUST match VKNBoundsKernelArgs in vulkanite.h */
struct BoundsConstants {
  box3f          *primBounds;
  HitGroupRecord *record;
  int             primCount;
};

/*! vulkanite launches bounds programs with (1024,N,1) work groups,
    where N is computed assuming that each work group processes a
    single primitive. We use larger work groups because those are more
    efficient, which means that we'll have some empty rows at the
    end. */
#define RTC_BOUNDS_WORKGROUP_SIZE 32
int getBoundsPrimID(uint3 threadID)
{ return int(threadID.x + threadID.y * 1024 * RTC_BOUNDS_WORKGROUP_SIZE); }

/*! defines the bounds program for a user geometry type, where 'fct' is
    a function of type box3f(DD *, int primID) */
#define RTC_EXPORT_BOUNDS(typeName,DD,fct)                              \
  [shader("compute")]                                                   \
  [numthreads(RTC_BOUNDS_WORKGROUP_SIZE,1,1)]                           \
  void typeName##_bounds(uint3 threadID : SV_DispatchThreadID,          \
                         uniform BoundsConstants args)                  \
  {                                                                     \
    rtcEnableInfAndNan();                                               \
    const int primID = getBoundsPrimID(threadID);                       \
    if (primID < args.primCount)                                        \
      args.primBounds[primID]                                           \
        = fct((DD *)args.record->programData,primID);                   \
  }

/*! defines the intersection program for a user geometry type, where
    'fct' is a function of type void(DD *) */
#define RTC_EXPORT_INTERSECT(typeName,DD,fct)                           \
  [shader("intersection")]                                              \
  void typeName##_intersect(uniform HitGroupRecord record)              \
  {                                                                     \
    rtcEnableInfAndNan();                                               \
    fct((DD *)record.programData);                                      \
  }

/*! to be called from intersection programs */
void reportIntersection(float t)
{
  RTCHitAttributes attributes = {};
  ReportHit(t,0,attributes);
}
