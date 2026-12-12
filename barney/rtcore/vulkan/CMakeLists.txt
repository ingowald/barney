# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
# CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(barney_rtc_vulkan STATIC
  VulkanContext.h
  VulkanContext.cpp
  Device.h
  Device.cpp
  Compute.cpp
  ComputeInterface.h
  TraceInterface.h
  Buffer.h
  Buffer.cpp
  Texture.h
  Texture.cpp
  Geom.h
  Geom.cpp
  Group.h
  Group.cpp
  Denoiser.h
  # software half type, as used in the native layer on all backends that
  # don't have their own
  ../cpu/Float16.h
  ../cpu/Float16.cpp
)
target_link_libraries(barney_rtc_vulkan
  PUBLIC
  barney_config_vulkan
  $<BUILD_INTERFACE:cuBQL_cpu_float3_static>
  PRIVATE
  vulkanite::vulkanite
)
# add current list dir so barney native can find/include barney_rtc.h
# without having to know which rtc directory is being used.
target_include_directories(barney_rtc_vulkan PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}
)
# other dependencies (e.g., anari) may well be installed into a directory
# that has another version of vulkanite's headers, so make sure that the one
# cmake found comes first
target_include_directories(barney_rtc_vulkan BEFORE PRIVATE
  $<TARGET_PROPERTY:vulkanite::vulkanite,INTERFACE_INCLUDE_DIRECTORIES>
)
rtc_library_properties(barney_rtc_vulkan)
