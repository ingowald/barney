// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/vulkan/ComputeInterface.h"
#include "rtcore/vulkan/VulkanContext.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! kernels get launched by name, but for template kernels that name
        is something like "(foo<ns::T>)". Slang can't have entry points
        with such names, so those have to be called "foo_T" */
    static std::string entryPointNameFor(const char *kernelName)
    {
      std::string result, word;
      for (const char *c = kernelName; *c; c++) {
        if (isalnum(*c) || *c == '_')
          word += *c;
        else if (*c == ':')
          // what we had until now was a namespace
          word.clear();
        else if (*c == '<' || *c == ',') {
          result += word + "_";
          word.clear();
        }
      }
      return result + word;
    }

    void launchKernel(Device *device,
                      const char *kernelName,
                      vec3ui numBlocks,
                      vec3ui blockSize,
                      const void *args,
                      size_t sizeOfArgs)
    {
      device->context->launchKernel(entryPointNameFor(kernelName),
                                    numBlocks,blockSize,
                                    args,sizeOfArgs);
    }

  }
}
