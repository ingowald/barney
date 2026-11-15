// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native/geometry/Cylinders.h"
#include "barney_rtc.h"

#include "native/geometry/CylindersPrograms.h"

RTC_DECLARE_GLOBALS(BARNEY_NS::native::OptixGlobals);

namespace BARNEY_NS {
  namespace native {
    RTC_EXPORT_USER_GEOM(Cylinders,Cylinders::DD,CylindersPrograms,false,false);
  }
}


