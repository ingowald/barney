// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/volume/StructuredData.h"
#include "native/volume/MCAccelerator.h"

RTC_DECLARE_GLOBALS(BARNEY_NS::native::OptixGlobals);

namespace BARNEY_NS {
  namespace native {
    
    struct MCAccel_Structured_Programs {
      static inline __rtc_device
      void bounds(const rtc::TraceInterface &ti,
                  const void *geomData,
                  owl::common::box3f &bounds,  
                  const int32_t primID)
      {
#if RTC_DEVICE_CODE
        MCVolumeAccel<StructuredDataSampler>
          ::boundsProg(ti,geomData,bounds,primID);
#endif
      }
    
      static inline __rtc_device
      void intersect(rtc::TraceInterface &ti)
      {
#if RTC_DEVICE_CODE
        MCVolumeAccel<StructuredDataSampler>
          ::isProg(ti);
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
      static constexpr int splitTraceKind = SPLIT_KIND_VOL_STRUCTURED;
#if RTC_DEVICE_CODE
      static inline __rtc_device
      void resolve(rtc::TraceInterface &ti)
      {
        // getRayTmax() = the recorded collision distance
        MCVolumeAccel<StructuredDataSampler>::template isProgImpl<VOL_RESOLVE>(ti);
      }
#endif
#endif
    };

    struct MCIsoAccel_Structured_Programs {
      static inline __rtc_device
      void bounds(const rtc::TraceInterface &ti,
                  const void *geomData,
                  owl::common::box3f &bounds,  
                  const int32_t primID)
      {
#if RTC_DEVICE_CODE
        MCIsoSurfaceAccel<StructuredDataSampler>
          ::boundsProg(ti,geomData,bounds,primID);
#endif
      }
    
      static inline __rtc_device
      void intersect(rtc::TraceInterface &ti)
      {
#if RTC_DEVICE_CODE
        MCIsoSurfaceAccel<StructuredDataSampler>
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
  
  
    RTC_EXPORT_USER_GEOM(StructuredMC,
                         typename MCVolumeAccel<StructuredDataSampler>::DD,
                         MCAccel_Structured_Programs,false,false);
    RTC_EXPORT_USER_GEOM(StructuredMC_Iso,
                         typename MCIsoSurfaceAccel<StructuredDataSampler>::DD,
                         MCIsoAccel_Structured_Programs,false,false);
  }
}



