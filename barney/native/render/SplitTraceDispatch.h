// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/render/SplitTraceKinds.h"

#if BARNEY_RTC_CUDA
/* only the cuda backend's split trace kernels use these; keep the program
   headers out of other backends' trace modules */
# include "native/geometry/SpheresIntersect.h"
# include "native/geometry/SpheresPrograms.h"
# include "native/geometry/CylindersPrograms.h"
# include "native/geometry/ConesPrograms.h"
# include "native/geometry/CapsulesPrograms.h"
# include "native/geometry/TrianglesPrograms.h"
# include "native/volume/MCAccelerator.h"
# include "native/volume/StructuredData.h"
# include "native/umesh/mc/UMeshCuBQLSampler.h"
# include "native/amr/BlockStructuredCuBQLSampler.h"
# if BARNEY_HAVE_NANOVDB
#  include "native/volume/NanoVDB.h"
# endif
#endif

namespace BARNEY_NS {
  namespace native {

#if RTC_DEVICE_CODE && BARNEY_RTC_CUDA
    /*! Compile-time dispatch of user-geometry intersection for the split
        trace kernels. Every case must be geometry-only (no shading, no
        function pointers): one indirect call anywhere in the traversal
        loop pins the kernel at the full register file. Returns false for
        kinds it does not know; the host never selects a split kernel for
        such worlds. */
    struct SplitTraceDispatch {
      /*! surfaces (modes 1 and 4) */
      static inline __rtc_device
      bool intersect(int kind, rtc::TraceInterface &ti)
      {
        switch (kind) {
        case SPLIT_KIND_SPHERES:
          SpheresSplitIntersect::intersect(ti);
          return true;
        case SPLIT_KIND_CYLINDERS:
          CylindersPrograms::splitIntersect(ti);
          return true;
        case SPLIT_KIND_CONES:
          ConesPrograms::splitIntersect(ti);
          return true;
        case SPLIT_KIND_CAPSULES:
          CapsulesPrograms::splitIntersect(ti);
          return true;
        default:
          return false;
        }
      }

      /*! resolve kernel (mode 2), triangle groups: shade the recorded
          hit by calling the (only) triangle program set inline; the
          function-pointer path pins m2 at the full register file */
      /*! user-geometry resolve (mode 15): the kind's resolve program
          inline, instead of m2's function pointer (254 registers and
          instruction-cache thrash across program sets) */
      static __forceinline__ __rtc_device
      bool resolveUser(int kind, rtc::TraceInterface &ti)
      {
        switch (kind) {
        case SPLIT_KIND_SPHERES:   SpheresPrograms::resolve(ti);   return true;
        case SPLIT_KIND_CYLINDERS: CylindersPrograms::resolve(ti); return true;
        case SPLIT_KIND_CONES:     ConesPrograms::resolve(ti);     return true;
        case SPLIT_KIND_CAPSULES:  CapsulesPrograms::resolve(ti);  return true;
        default: return false;
        }
      }

      /*! AMR resolve (m17 only; see SplitTraceDispatchAmr) */
      static __forceinline__ __rtc_device
      bool resolveAmr(int kind, rtc::TraceInterface &ti) { return false; }

      static __forceinline__ __rtc_device
      bool resolveTriangles(rtc::TraceInterface &ti)
      {
        TrianglesPrograms::resolve(ti);
        return true;
      }

      /*! surfaces and macro-cell volumes (mode 5 only: the field
          samplers are large, so the surface-only kernels never see
          them) */
      static inline __rtc_device
      bool intersectAll(int kind, rtc::TraceInterface &ti)
      {
        switch (kind) {
        case SPLIT_KIND_VOL_STRUCTURED:
          MCVolumeAccel<StructuredDataSampler>
            ::template isProgImpl<VOL_TRAVERSE>(ti);
          return true;
        case SPLIT_KIND_VOL_UMESH:
          MCVolumeAccel<UMeshCuBQLSampler>
            ::template isProgImpl<VOL_TRAVERSE>(ti);
          return true;
        case SPLIT_KIND_VOL_AMR:
          MCVolumeAccel<BlockStructuredCuBQLSampler>
            ::template isProgImpl<VOL_TRAVERSE>(ti);
          return true;
#if BARNEY_HAVE_NANOVDB
# define BARNEY_NANOVDB_SPLIT_CASE(BuildType, Suffix, EnumName)          \
        case SPLIT_KIND_VOL_NANOVDB_##EnumName:                          \
          MCVolumeAccel<NanoVDBDataSampler<BuildType>>                   \
            ::template isProgImpl<VOL_TRAVERSE>(ti);                     \
          return true;
        BARNEY_NANOVDB_FLOAT_TYPES(BARNEY_NANOVDB_SPLIT_CASE)
# undef BARNEY_NANOVDB_SPLIT_CASE
#endif
        default:
          return intersect(kind,ti);
        }
      }

      /*! filtering split kernels (modes 4 and 5): decide, inside
          traversal, whether a candidate hit counts. Triangles run their
          any-hit in FILTER phase (cut plane, hit IDs, stochastic/mask
          coverage with the same RNG updates as the legacy path). User
          geometry is only ever opaque here (host check), so only the cut
          plane applies -- except volumes, which the legacy path does not
          clip either. */
      template<bool FAST = false>
      static inline __rtc_device
      void filterHit(int kind, bool isTriangles, rtc::TraceInterface &ti)
      {
        if (isTriangles) {
          if constexpr (FAST) TrianglesPrograms::filterFast(ti);
          else TrianglesPrograms::filter(ti);
          return;
        }
        if (isVolumeSplitKind(kind))
          return;
        if (OptixGlobals::hitOnInvisibleSide(OptixGlobals::get(ti),
                                             ti.getRayTmax(),ti))
          ti.ignoreIntersection();
      }
    };

    /*! dispatcher of the AMR-volume kernels (modes 16/17: worlds of
        triangles + block-structured AMR volumes only, host-checked): the
        volume program is inlined instead of called through the all-kinds
        switch, so these kernels keep their own register count and can be
        capped. A separate type (chosen in TraceRays::run, where the mode
        is a literal) so that no other kernel compiles this code. */
    struct SplitTraceDispatchAmr : public SplitTraceDispatch {
      static __forceinline__ __rtc_device
      bool intersectAll(int kind, rtc::TraceInterface &ti)
      {
        if (kind != SPLIT_KIND_VOL_AMR) return false;
        MCVolumeAccel<BlockStructuredCuBQLSampler>
          ::template isProgImpl<VOL_TRAVERSE>(ti);
        return true;
      }
      static __forceinline__ __rtc_device
      bool resolveAmr(int kind, rtc::TraceInterface &ti)
      {
        if (kind != SPLIT_KIND_VOL_AMR) return false;
        MCVolumeAccel<BlockStructuredCuBQLSampler>
          ::template isProgImpl<VOL_RESOLVE>(ti);
        return true;
      }
    };
#endif

  }
}
