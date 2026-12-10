# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
# CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ------------------------------------------------------------------
# embree setup shared by the 'cpu' and 'sycl' rtcore backends. Creates
# an interface target 'barney_embree' that the backends link
# against. Only the first inclusion does anything, so if both
# backends are enabled they share one embree (which then gets built
# with SYCL support, and still works for the cpu backend).
# ------------------------------------------------------------------

if (TARGET barney_embree)
  return()
endif()

option(USE_SYSTEM_EMBREE "Use a system-installed embree (via find_package) instead of the embree submodule" OFF)

add_library(barney_embree INTERFACE)

if (USE_SYSTEM_EMBREE)
  find_package(embree 4.4.0)
else()
  set(embree_FOUND OFF)
endif()

if (embree_FOUND)
  message("found embree ... version ${EMBREE_VERSION}")
  if (BARNEY_BACKEND_SYCL AND NOT EMBREE_SYCL_SUPPORT)
    message(FATAL_ERROR
      "the barney sycl backend requires an embree built with "
      "EMBREE_SYCL_SUPPORT, but the embree in ${embree_DIR} was "
      "built without it. Either turn off USE_SYSTEM_EMBREE, or point "
      "embree_DIR to an embree with SYCL support.")
  endif()
  target_compile_definitions(barney_embree INTERFACE
    -DBARNEY_EXTERNAL_EMBREE=1
  )
  target_link_libraries(barney_embree INTERFACE embree)
else()
  if (APPLE AND ${CMAKE_SYSTEM_PROCESSOR} STREQUAL "arm64")
    set(COMPILE_FOR_ARM ON)
  elseif (UNIX AND ${CMAKE_SYSTEM_PROCESSOR} STREQUAL "aarch64")
    set(COMPILE_FOR_ARM ON)
  else()
    set(COMPILE_FOR_ARM OFF)
  endif()

  set(EMBREE_GEOMETRY_CURVE OFF)
  set(EMBREE_GEOMETRY_POINT OFF)
  option(EMBREE_GEOMETRY_CURVE          "" OFF)
  option(EMBREE_GEOMETRY_GRID           "" OFF)
  option(EMBREE_GEOMETRY_INSTANCE       "" ON)
  option(EMBREE_GEOMETRY_INSTANCE_ARRAY "" ON)
  #option(EMBREE_GEOMETRY_POINT          "" ON)
  option(EMBREE_GEOMETRY_QUAD           "" ON)
  option(EMBREE_GEOMETRY_SUBDIVISION    "" OFF)
  option(EMBREE_GEOMETRY_TRIANGLE       "" ON)
  option(EMBREE_GEOMETRY_USER           "" ON)
  if (COMPILE_FOR_ARM)
    option(EMBREE_ISA_NEON           "" OFF)
    option(EMBREE_ISA_NEON2X         "" ON)
  else()
    option(EMBREE_ISA_AVX            "" OFF)
    option(EMBREE_ISA_AVX2           "" OFF)
    option(EMBREE_ISA_AVX512         "" OFF)
    option(EMBREE_ISA_SSE42          "" ON)
    option(EMBREE_ISA_SSE2           "" OFF)
  endif()
  option(EMBREE_ISPC_SUPPORT             "" OFF)
  option(EMBREE_STATIC_LIB               "" ON)
  option(EMBREE_STAT_COUNTERS            "" OFF)
  if (BARNEY_BACKEND_SYCL)
    # the sycl backend uses embree's sycl (gpu) support
    set(EMBREE_SYCL_SUPPORT ON CACHE BOOL "" FORCE)
  else()
    option(EMBREE_SYCL_SUPPORT           "" OFF)
  endif()
  option(EMBREE_TUTORIALS                "" OFF)
  option(EMBREE_TUTORIALS_GLFW           "" OFF)
  set(EMBREE_TASKING_SYSTEM "INTERNAL" CACHE STRING "" FORCE)
  set(EMBREE_MAX_INSTANCE_LEVEL_COUNT "1" CACHE STRING "" FORCE)
  if (BARNEY_BACKEND_SYCL)
    # embree's sycl code does not support an api namespace
    set(EMBREE_API_NAMESPACE "" CACHE STRING "" FORCE)
  else()
    set(EMBREE_API_NAMESPACE embree_for_barney CACHE STRING "" FORCE)
  endif()
  add_subdirectory(${PROJECT_SOURCE_DIR}/submodules/embree
    builddir_rtc_embree EXCLUDE_FROM_ALL)
  target_link_libraries(barney_embree INTERFACE embree tasking)
  target_compile_definitions(barney_embree INTERFACE TASKING_INTERNAL)
  target_include_directories(barney_embree INTERFACE
    ${PROJECT_SOURCE_DIR}//submodules/embree/
    ${PROJECT_SOURCE_DIR}//submodules/embree/common
  )
  target_include_directories(embree PRIVATE
    ${PROJECT_SOURCE_DIR}//submodules/embree/
    ${PROJECT_SOURCE_DIR}//submodules/embree/common
  )
  target_include_directories(tasking PRIVATE
    ${PROJECT_SOURCE_DIR}//submodules/embree/
    ${PROJECT_SOURCE_DIR}//submodules/embree/common
  )
  if (WIN32)
    target_compile_options(barney_embree
      INTERFACE
      /D__SSE__ /D__SSE2__ /D__SSE3__ /D__SSSE3__ /D__SSE4_1__ /D__SSE4_2__
    )
  elseif(COMPILE_FOR_ARM)
    target_compile_options(barney_embree
      INTERFACE
      -flax-vector-conversions -fsigned-char
    )
  endif()
endif()
