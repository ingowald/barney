// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/vulkan/Geom.h"
#include "rtcore/vulkan/VulkanContext.h"

namespace BARNEY_NS {
  namespace rtc {

    GeomType::GeomType(Device *device,
                       Kind kind,
                       const std::string &typeName,
                       size_t sizeOfDD,
                       bool has_ah, bool has_ch)
      : device(device),
        kind(kind),
        sizeOfDD(sizeOfDD),
        vkn(device->context->getGeomType
            (typeName,
             kind == USER ? VKN_GEOM_USER : VKN_GEOM_TRIANGLES,
             has_ah,has_ch))
    {}

    Geom *GeomType::createGeom()
    { return new Geom(this); }

    Geom::Geom(GeomType *gt)
      : gt(gt),
        d_programData(gt->device->context->alloc(gt->sizeOfDD))
    {}

    Geom::~Geom()
    { gt->device->context->free(d_programData); }

    void Geom::setDD(const void *dd)
    { gt->device->copy(d_programData,dd,gt->sizeOfDD); }

    void Geom::setPrimCount(int primCount)
    {
      assert(gt->kind == GeomType::USER);
      this->numPrims = primCount;
    }

    void Geom::setVertices(Buffer *vertices, int numVertices)
    {
      assert(gt->kind == GeomType::TRIANGLES);
      this->d_vertices  = vertices ? vertices->getDD() : 0;
      this->numVertices = numVertices;
    }

    void Geom::setIndices(Buffer *indices, int numIndices)
    {
      assert(gt->kind == GeomType::TRIANGLES);
      this->d_indices = indices ? indices->getDD() : 0;
      this->numPrims  = numIndices;
    }

    bool Geom::isEmpty() const
    {
      return numPrims <= 0
        || (gt->kind == GeomType::TRIANGLES
            && (numVertices <= 0 || !d_vertices || !d_indices));
    }

  }
}
