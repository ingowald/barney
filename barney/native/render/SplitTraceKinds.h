// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/* Force-inline for device program code shared by all backends: the
   legacy (function-pointer) programs wrap these helpers, and a non-inlined
   helper adds a second ABI call per candidate hit. */
#if defined(__CUDACC__) || defined(__HIPCC__)
# define BARNEY_PROGRAM_INLINE __forceinline__
#else
# define BARNEY_PROGRAM_INLINE inline
#endif

namespace BARNEY_NS {
  namespace native {

    /*! User-geometry kinds the split trace kernel can intersect without a
        function pointer (see SplitTraceDispatch.h). A program set opts in
        with 'static constexpr int splitTraceKind = <kind>;' plus a
        'resolve' program; 0 means "not supported", which makes the host
        fall back to the legacy trace kernel. */
    enum SplitTraceKind : int {
      SPLIT_KIND_NONE    = 0,
      SPLIT_KIND_SPHERES   = 1,
      SPLIT_KIND_CYLINDERS = 2,
      SPLIT_KIND_CONES     = 3,
      SPLIT_KIND_CAPSULES  = 4,
      // macro-cell volumes (MCVolumeAccel<sampler>)
      SPLIT_KIND_VOL_STRUCTURED     = 16,
      SPLIT_KIND_VOL_UMESH          = 17,
      SPLIT_KIND_VOL_AMR            = 18,
      SPLIT_KIND_VOL_NANOVDB_Float  = 19,
      SPLIT_KIND_VOL_NANOVDB_Fp4    = 20,
      SPLIT_KIND_VOL_NANOVDB_Fp8    = 21,
      SPLIT_KIND_VOL_NANOVDB_Fp16   = 22,
      SPLIT_KIND_VOL_NANOVDB_FpN    = 23,
    };

    /*! MCVolumeAccel<..>::isProgImpl modes */
    enum VolumeProgMode : int { VOL_LEGACY = 0, VOL_TRAVERSE = 1, VOL_RESOLVE = 2 };

    inline constexpr bool isVolumeSplitKind(int kind)
    { return kind >= SPLIT_KIND_VOL_STRUCTURED; }

  }
}
