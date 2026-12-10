# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
# CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# embree, with sycl support (either the submodule, or a system one if
# USE_SYSTEM_EMBREE)
include(${CMAKE_CURRENT_LIST_DIR}/../embree.cmake)

add_library(barney_rtc_sycl STATIC
  Device.cpp
  Buffer.cpp
  Texture.cpp
  GeomType.cpp
  Geom.cpp
  Group.cpp
  TraceInterface.cpp
)
target_link_libraries(barney_rtc_sycl PUBLIC
  barney_embree
  barney_config_sycl
  $<BUILD_INTERFACE:cuBQL_cpu_float3_static>
)
# add current list dir so barney native can find/include barney_rtc.h
# without having to know which rtc directory is being used.
target_include_directories(barney_rtc_sycl PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}
)
# everything that includes barney_rtc.h needs to be compiled as sycl,
# and everything that links device code has to be linked as sycl
target_compile_options(barney_rtc_sycl PUBLIC
  $<$<COMPILE_LANGUAGE:CXX>:${BARNEY_SYCL_COMPILE_OPTIONS}>)
target_link_options(barney_rtc_sycl INTERFACE ${BARNEY_SYCL_LINK_OPTIONS})
rtc_library_properties(barney_rtc_sycl)
