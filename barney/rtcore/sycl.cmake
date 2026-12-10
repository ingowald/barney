# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
# CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ------------------------------------------------------------------
# 'sycl' backend: instantiates all the barney classes, device
# programs, etcpp - except the api itself - as SYCL kernels, using
# embree's SYCL support (ie, hardware ray tracing on Intel Xe GPUs)
# for ray traversal. Requires the CXX compiler to be a SYCL compiler
# (Intel oneAPI icpx); the top-level CMakeLists checks for that.
# ------------------------------------------------------------------

message("enabling SYCL backend (via embree on level-zero GPUs)")

set(BARNEY_SYCL_AOT_DEVICES "" CACHE STRING
  "GPU(s) to ahead-of-time compile the sycl backend for, as accepted by ocloc's -device (e.g., 'dg2' or 'pvc'). Empty means JIT compilation at first use.")

# compile options for every source that sees sycl/barney_rtc.h
set(BARNEY_SYCL_COMPILE_OPTIONS
  -fsycl
  -fsycl-unnamed-lambda
  # device function pointers (for embree callbacks and geometry
  # programs), see RTC_SYCL_INDIRECTLY_CALLABLE
  "SHELL:-Xclang -fsycl-allow-func-ptr"
)

# link options for every library or executable that (transitively)
# contains sycl device code. Device code split must be 'off': device
# function pointers obtained in one kernel get called from another,
# so all kernels have to live in the same device image.
set(BARNEY_SYCL_LINK_OPTIONS
  -fsycl
  -fsycl-device-code-split=off
)
# same options embree uses for its own gpu code
# (inner quotes are single quotes on purpose: cmake drops nested
# escaped double quotes inside SHELL: options)
set(BARNEY_SYCL_OCL_OPTIONS
  "-cl-intel-greater-than-4GB-buffer-required -options '-cl-intel-force-global-mem-allocation -cl-intel-no-local-to-generic'")
if (BARNEY_SYCL_AOT_DEVICES)
  list(APPEND BARNEY_SYCL_COMPILE_OPTIONS -fsycl-targets=spir64_gen)
  list(APPEND BARNEY_SYCL_LINK_OPTIONS
    -fsycl-targets=spir64_gen
    "SHELL:-Xsycl-target-backend=spir64_gen \"-device ${BARNEY_SYCL_AOT_DEVICES} ${BARNEY_SYCL_OCL_OPTIONS}\"")
else()
  list(APPEND BARNEY_SYCL_LINK_OPTIONS
    "SHELL:-Xsycl-target-backend=spir64 \"${BARNEY_SYCL_OCL_OPTIONS}\"")
endif()

function(rtc_library_properties lib)
  target_compile_options(${lib} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${BARNEY_SYCL_COMPILE_OPTIONS}>)
  get_target_property(lib_type ${lib} TYPE)
  if (lib_type STREQUAL "SHARED_LIBRARY" OR lib_type STREQUAL "EXECUTABLE"
      OR lib_type STREQUAL "MODULE_LIBRARY")
    target_link_options(${lib} PRIVATE ${BARNEY_SYCL_LINK_OPTIONS})
  endif()
endfunction()

function(rtc_build_device_sources libname)
  message("rtc-sycl: dev lib ${libname} adding device sources ${ARGN}")
  add_library(${libname} OBJECT ${ARGN})
  target_compile_definitions(${libname} PRIVATE
    -DBARNEY_DEVICE_PROGRAM=1)
  rtc_configure_source(${ARGN})
  target_link_libraries(${libname} PUBLIC barney_rtc_sycl)
  rtc_library_properties(${libname})
endfunction()

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/sycl)
