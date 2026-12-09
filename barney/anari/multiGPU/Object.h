// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "anari/multiGPU/Device.h"
#include "helium/BaseObject.h"
#include <vector>

namespace BARNEY_NS {
  namespace anari {
    namespace multiGPU {

      /*! mix-in for every object created on a multiGPU::Device: keeps
          that object's per-GPU child objects (one per slot, each
          living on that slot's child device), and knows how to
          forward the object's parameters to them */
      struct Proxy {
        Proxy(Device *device, std::vector<ANARIObject> children);
        virtual ~Proxy();

        /*! returns the child object on the given slot for the given
            (multiGPU-device) object; null for null objects. throws if
            the object was not created by a multiGPU device */
        static ANARIObject childOf(helium::BaseObject *object, int slot);

        /*! sets (and commits) the given object's current (committed)
            parameters on each of its child objects, replacing
            whatever parameters those had before */
        void forwardParameters(helium::BaseObject *self);

        /*! queries the given property from the first GPU's child */
        bool forwardGetProperty(const std::string_view &name,
                                ANARIDataType type,
                                void *ptr,
                                uint64_t size,
                                uint32_t flags);

        Device *const device;
        /*! the per-GPU child objects, indexed by slot */
        std::vector<ANARIObject> const children;
      };

      /*! a generic object on a multiGPU::Device - camera, geometry,
          material, world, etc - that does nothing but capture its
          parameters, and forward those to its per-GPU children */
      struct Object : public helium::BaseObject, public Proxy
      {
        Object(Device *device, ANARIDataType type, const char *subtype);

        bool isValid() const override { return true; }
        bool getProperty(const std::string_view &name,
                         ANARIDataType type,
                         void *ptr,
                         uint64_t size,
                         uint32_t flags) override;
        void commitParameters() override;
        void finalize() override {}
      };

    }
  }
}
