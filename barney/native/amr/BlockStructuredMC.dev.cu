// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file BlockStructuredMC.dev.cu implements a macro-cell accelerated
  unstructured mesh data type.

  This particular voluem type:

  - uses cubql to accelerate point-in-element queries (for the
  scalar field evaluation)

  - uses macro cells and DDA traversal for domain traversal
*/

#include "native/amr/BlockStructuredCuBQLSampler.h"
#include "native/volume/DDA.h"

RTC_DECLARE_GLOBALS(BARNEY_NS::native::OptixGlobals);

namespace BARNEY_NS {
  namespace native {
    
    struct BlockStructuredMC_Programs {
    
      static inline __rtc_device
      void bounds(const rtc::TraceInterface &ti,
                  const void *geomData,
                  owl::common::box3f &bounds,  
                  const int32_t primID)
      {
#if RTC_DEVICE_CODE
        MCVolumeAccel<BlockStructuredCuBQLSampler>::boundsProg(ti,geomData,bounds,primID);
#endif
      }

      static inline __rtc_device
      void intersect(rtc::TraceInterface &ti)
      {
#if RTC_DEVICE_CODE
        MCVolumeAccel<BlockStructuredCuBQLSampler>::isProg(ti);
#endif
      }
    
      static inline __rtc_device
      void closestHit(rtc::TraceInterface &ti)
      { /* nothing to do */ }
    
      static inline __rtc_device
      void anyHit(rtc::TraceInterface &ti)
      { /* nothing to do */ }

#if BARNEY_RTC_CUDA
      /*! split trace: volume kind for the traverse kernel's dispatch, and
          the resolve program that shades the recorded collision */
      static constexpr int splitTraceKind = SPLIT_KIND_VOL_AMR;
#if RTC_DEVICE_CODE
      static inline __rtc_device
      void resolve(rtc::TraceInterface &ti)
      {
        // getRayTmax() = the recorded collision distance
        MCVolumeAccel<BlockStructuredCuBQLSampler>::template isProgImpl<VOL_RESOLVE>(ti);
      }
#endif
#endif
    };


    struct MCIsoAccel_BlockStructured_Programs {
      static inline __rtc_device
      void bounds(const rtc::TraceInterface &ti,
                  const void *geomData,
                  owl::common::box3f &bounds,  
                  const int32_t primID)
      {
#if RTC_DEVICE_CODE
        MCIsoSurfaceAccel<BlockStructuredCuBQLSampler>
          ::boundsProg(ti,geomData,bounds,primID);
#endif
      }
    
      static inline __rtc_device
      void intersect(rtc::TraceInterface &ti)
      {
#if RTC_DEVICE_CODE
        MCIsoSurfaceAccel<BlockStructuredCuBQLSampler>
          ::isProg(ti);
#endif
      }
    
      static inline __rtc_device
      void closestHit(rtc::TraceInterface &ti)
      { /* nothing to do */ }
    
      static inline __rtc_device
      void anyHit(rtc::TraceInterface &ti)
      { /* nothing to do */ }
    };
  


    
    using BlockStructuredMC = MCVolumeAccel<BlockStructuredCuBQLSampler>;
    using BlockStructuredMC_Iso = MCIsoSurfaceAccel<BlockStructuredCuBQLSampler>;

    RTC_EXPORT_USER_GEOM(BlockStructuredMC,
                         BlockStructuredMC::DD,
                         BlockStructuredMC_Programs,
                         false,false);
    RTC_EXPORT_USER_GEOM(BlockStructuredMC_Iso,
                         BlockStructuredMC_Iso::DD,
                         MCIsoAccel_BlockStructured_Programs,
                         false,false);
  }
}

