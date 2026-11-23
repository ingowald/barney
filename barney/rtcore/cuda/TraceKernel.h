// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/cudaCommon/Device.h"

namespace BARNEY_NS {
  namespace rtc {
    
    struct Device;

    /*! d_lpData: device copy of the launch params; h_lpData: host copy,
        so the launcher can choose kernels from host-visible state */
    typedef void (*TraceLaunchFct)(Device *device, vec2i dims,
                                   const void *d_lpData,
                                   const void *h_lpData);
    
    struct TraceKernel2D {
      TraceKernel2D(Device *device,
                    size_t sizeOfLP,
                    TraceLaunchFct traceLaunchFct);
      ~TraceKernel2D();
      void launch(vec2i launchDims,
                  const void *kernelData);
      /*! launch with launch params already on the device (written by a
          kernel, see Context::prepareTraceLP); kernelData is the host
          copy, used to pick the kernels */
      void launchPrepared(vec2i launchDims,
                          const void *kernelData);
      
      Device        *const device;
      TraceLaunchFct const traceLaunchFct;
      size_t         const sizeOfLP;
      void          *d_lpData = 0;
    };

  }
}

#define RTC_IMPORT_TRACE2D(fileNameBase,name,sizeOfLP)          \
  void rtc_cuda_launch_##name(rtc::Device *device,              \
                              vec2i dims,                       \
                              const void *lpData,               \
                              const void *h_lpData);            \
                                                                \
  rtc::TraceKernel2D *createTrace_##name(rtc::Device *device)   \
  {                                                             \
    return new rtc::TraceKernel2D                               \
      (device,sizeOfLP,rtc_cuda_launch_##name);                 \
  }                                                             \
    
