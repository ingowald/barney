# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
# CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# embree (either the submodule, or a system one if USE_SYSTEM_EMBREE)
include(${CMAKE_CURRENT_LIST_DIR}/../embree.cmake)

add_library(barney_rtc_cpu STATIC
  Float16.cpp
  Compute.cpp
  Device.cpp
  Buffer.cpp
  Texture.cpp
  GeomType.cpp
  Geom.cpp
  Triangles.cpp
  UserGeom.cpp
  Group.cpp
  Denoiser.cpp
)
target_link_libraries(barney_rtc_cpu PUBLIC
  barney_embree
  barney_config_cpu
)

# add current list dir so barney native can find/include barney_rtc.h
# without having to know which rtc directory is being used.
target_include_directories(barney_rtc_cpu PUBLIC
  ${CMAKE_CURRENT_LIST_DIR}
)
rtc_library_properties(barney_rtc_cpu)
if (BARNEY_OIDN_EMBREE)
  target_link_libraries(barney_rtc_cpu PUBLIC OpenImageDenoise)
endif()
target_link_libraries(barney_rtc_cpu PUBLIC
  $<BUILD_INTERFACE:cuBQL_cpu_float3_static>
)

# macro(rtc_configure_source)
#   foreach(src ${ARGN})
#     get_filename_component(ext "${src}" EXT)
#     if (ext STREQUAL ".cu")
#       set_source_files_properties(${src} PROPERTIES
#         LANGUAGE CXX
#       )
#     endif()
#   endforeach()
# endmacro()

