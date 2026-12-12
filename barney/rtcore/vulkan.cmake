# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
# CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ------------------------------------------------------------------
# 'vulkan' backend: ray tracing and compute through vulkan, using the
# vulkanite library (https://github.com/vulkanite/vulkanite). Unlike
# all other backends this does not compile any of barney's .cu files
# for the device: all device code for this backend is written in slang,
# and lives in rtcore/vulkan/slang and native/slang.
# ------------------------------------------------------------------

message("#barney: enabling vulkan backend (via vulkanite)")

if (BARNEY_USE_SYSTEM_VULKANITE)
  find_package(vulkanite REQUIRED)
  # barney's other directories also need to link to this
  set_target_properties(vulkanite::vulkanite PROPERTIES IMPORTED_GLOBAL TRUE)

  # we need a vulkanite that has vknHostPinnedBufferCreate(); its version
  # number doesn't tell.
  get_target_property(vulkanite_include_dirs vulkanite::vulkanite
    INTERFACE_INCLUDE_DIRECTORIES)
  foreach(dir ${vulkanite_include_dirs})
    if (EXISTS ${dir}/vulkanite/vulkanite.h)
      file(STRINGS ${dir}/vulkanite/vulkanite.h has_host_pinned_buffers
        REGEX "vknHostPinnedBufferCreate")
      if (NOT has_host_pinned_buffers)
        message(FATAL_ERROR
          "#barney: the vulkanite found in ${vulkanite_DIR} is too old. "
          "Please use the version in submodules/vulkanite "
          "(BARNEY_USE_SYSTEM_VULKANITE=OFF), see doc/VulkanBackend.md")
      endif()
    endif()
  endforeach()
else()
  if (NOT EXISTS ${PROJECT_SOURCE_DIR}/submodules/vulkanite/CMakeLists.txt)
    message(FATAL_ERROR "#barney: submodules/vulkanite is missing. Please run "
      "'git submodule update --init --recursive'")
  endif()
  # vulkanite has this on by default. can still be enabled by the user
  set(VKN_VALIDATION_ENABLED OFF CACHE BOOL "Enable Vulkan Validation Layer?")
  add_subdirectory(${PROJECT_SOURCE_DIR}/submodules/vulkanite
    builddir_vulkanite EXCLUDE_FROM_ALL)
endif()

# same hint variable (and program name) that vulkanite uses
find_program(CMAKE_SLANG_COMPILER slangc)
if (NOT CMAKE_SLANG_COMPILER)
  message(FATAL_ERROR "#barney: the vulkan backend requires the slang compiler "
    "(slangc). Please install it, or set CMAKE_SLANG_COMPILER")
endif()

function(rtc_library_properties lib)
  set_target_properties(${lib}
    PROPERTIES
    POSITION_INDEPENDENT_CODE    ON
    VISIBILITY_INLINES_HIDDEN    ON
    CXX_VISIBILITY_PRESET        hidden
  )
endfunction()

# compiles each of the given slang files to SPIR-V, and creates a static
# library that contains all of these, plus the 'deviceModules' list
# that rtcore/vulkan/VulkanContext.h expects. The '.dev.cu' files that
# barney/native passes to this function are for the other backends, all
# we do is to check that we know about a slang equivalent for each.
#
# this is deliberately not using vulkanite's own vkn_embed_devicecode():
# - barney shares lots of nested structs between C++ and slang, which
#   requires C layout rules. vulkanite's macro uses 'scalar' layout, in
#   which a struct member following a nested struct can end up in that
#   nested struct's tail padding.
# - vulkanite's macro does not track included files
function(rtc_build_device_sources libname)
  # this gets called from barney/native, so can't use variables set in
  # this file
  set(vulkan_dir ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/vulkan)
  set(slang_flags
    -profile sm_6_7
    -target spirv
    -emit-spirv-directly
    -fvk-use-c-layout
    -fvk-use-entrypoint-name
    -matrix-layout-row-major
    -ignore-capabilities
    -O2
  )
  include(${CMAKE_CURRENT_SOURCE_DIR}/slang/sources.cmake)
  foreach(src ${ARGN})
    if (NOT (${src} IN_LIST BARNEY_SLANG_IMPLEMENTED_DEV_SOURCES))
      message(WARNING
        "#barney: vulkan backend has no slang version of ${src}")
    endif()
  endforeach()

  set(out_dir ${CMAKE_CURRENT_BINARY_DIR}/slang)
  file(MAKE_DIRECTORY ${out_dir})
  set(embedded_sources)
  set(module_decls   "")
  set(module_entries "")
  foreach(src ${BARNEY_SLANG_SOURCES})
    get_filename_component(abs_src ${src} ABSOLUTE
      BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/slang)
    get_filename_component(name ${src} NAME_WE)
    set(spv ${out_dir}/${name}.spv)
    set(dep ${out_dir}/${name}.d)
    set(cpp ${out_dir}/${name}.spv.cpp)
    add_custom_command(
      OUTPUT ${spv}
      COMMAND ${CMAKE_SLANG_COMPILER} ${abs_src} ${slang_flags}
        -I${PROJECT_SOURCE_DIR}/barney
        -I${PROJECT_SOURCE_DIR}/3rdParty/nanovdb/include
        -depfile ${dep}
        -o ${spv}
      DEPENDS ${abs_src}
      DEPFILE ${dep}
      COMMENT "Building slang device code ${src}"
      VERBATIM)
    add_custom_command(
      OUTPUT ${cpp}
      COMMAND ${CMAKE_COMMAND}
        -DINPUT=${spv} -DOUTPUT=${cpp} -DNAME=${name}
        -DNAMESPACE=${BARNEY_ANARI_LIBRARY_NAME}_${backend}
        -P ${vulkan_dir}/embedSpirv.cmake
      DEPENDS ${spv} ${vulkan_dir}/embedSpirv.cmake
      COMMENT "Embedding slang device code ${src}"
      VERBATIM)
    list(APPEND embedded_sources ${cpp})
    string(APPEND module_decls
      "    extern const unsigned char spirv_${name}[];\n"
      "    extern const size_t sizeof_spirv_${name};\n")
    string(APPEND module_entries
      "      { \"${name}\", spirv_${name}, sizeof_spirv_${name} },\n")
  endforeach()

  configure_file(
    ${vulkan_dir}/deviceModules.cpp.in
    ${out_dir}/deviceModules.cpp
    @ONLY)
  add_library(${libname} STATIC
    ${out_dir}/deviceModules.cpp
    ${embedded_sources})
  rtc_library_properties(${libname})
  # the rtc library is what actually uses those modules
  target_link_libraries(barney_rtc_vulkan PUBLIC
    $<BUILD_INTERFACE:${libname}>)
endfunction()

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/vulkan)
