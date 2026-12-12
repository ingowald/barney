// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


/*! \file tests/vulkan_layouts.cpp The vulkan backend's device code is
    written in slang, and thus needs its own versions of all the structs
    that host and device share. This test makes sure that both versions
    agree on sizes and member offsets. */

#include "native/Camera.h"
#include "native/fb/TiledFB.h"
#include "native/geometry/Capsules.h"
#include "native/geometry/Cones.h"
#include "native/geometry/Cylinders.h"
#include "native/geometry/Spheres.h"
#include "native/geometry/Triangles.h"
#include "native/render/OptixGlobals.h"
#include "native/render/Ray.h"
#include "native/render/RayQueue.h"
#include "native/render/Renderer.h"
#include "native/render/Sampler.h"
#include "native/material/DeviceMaterial.h"
#include "native/volume/StructuredData.h"
#include "native/volume/NanoVDB.h"
#include "native/umesh/mc/UMeshCuBQLSampler.h"
#include "native/amr/BlockStructuredCuBQLSampler.h"
#include <cstddef>
#include <cstdio>

// offsetof() is only 'conditionally supported' for types that have base
// classes or constructors; but all our compilers do support it
#pragma GCC diagnostic ignored "-Winvalid-offsetof"

namespace BARNEY_NS {
  namespace native {

    __rtc_global void _layoutCheck(const rtc::ComputeInterface &,
                                   uint32_t *offsets)
    {}

    struct Expected { const char *what; size_t value; };
    static const Expected expected[] = {
#define LAYOUT_STRUCT(S,CppType) \
      { "array stride of " #CppType, sizeof(CppType) },                 \
      { "sizeof(" #CppType ")", sizeof(CppType) },
#define LAYOUT_MEMBER(S,member,CppType,cppMember) \
      { #CppType "::" #cppMember, offsetof(CppType,cppMember) },
#include "native/slang/layouts.inl"
    };

    int checkLayouts()
    {
      const int count = sizeof(expected)/sizeof(expected[0]);
      rtc::Device rtc(0);
      std::vector<uint32_t> onDevice(count);
      uint32_t *d_offsets = (uint32_t *)rtc.allocMem(count*sizeof(uint32_t));
      __rtc_launch(&rtc,_layoutCheck,1,1,d_offsets);
      rtc.copy(onDevice.data(),d_offsets,count*sizeof(uint32_t));
      rtc.freeMem(d_offsets);
      int numErrors = 0;
      for (int i=0;i<count;i++)
        if (onDevice[i] != expected[i].value) {
          printf("MISMATCH: %s is %zi in C++, but %u in slang\n",
                 expected[i].what,expected[i].value,onDevice[i]);
          numErrors++;
        }
      printf("checked %i sizes and offsets, %i mismatches\n",count,numErrors);
      return numErrors;
    }
  }
}

int main(int, char **)
{ return BARNEY_NS::native::checkLayouts() ? 1 : 0; }
