// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/geometry/Cones.h"
#include "barney_rtc.h"

#include "native/geometry/ConesPrograms.h"

RTC_DECLARE_GLOBALS(BARNEY_NS::native::OptixGlobals);

namespace BARNEY_NS {
  namespace native {
    RTC_EXPORT_USER_GEOM(Cones,Cones::DD,ConesPrograms,false,false);
  }
} // ::BARNEY_NS

