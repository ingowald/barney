// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/sycl/Geom.h"

namespace BARNEY_NS {
  namespace rtc {

    Geom::Geom(GeomType *type)
      : type(type)
    {
      Device *device = type->device;
      record = (GeomRecord*)device->allocMem(sizeof(GeomRecord)+type->sizeOfDD);
      GeomRecord hr;
      memset(&hr,0,sizeof(hr));
      hr.ah = type->ah;
      hr.ch = type->ch;
      if (auto ut = dynamic_cast<UserGeomType*>(type))
        hr.intersect = ut->intersect;
      device->copy(record,&hr,sizeof(hr));
      device->memsetAsync(record+1,0,type->sizeOfDD);
    }

    Geom::~Geom()
    {
      type->device->freeMem(record);
    }

    void Geom::setDD(const void *dd)
    {
      type->device->copy(record+1,dd,type->sizeOfDD);
    }

    // ------------------------------------------------------------------
    // triangles
    // ------------------------------------------------------------------

    TrianglesGeom::TrianglesGeom(TrianglesGeomType *type)
      : Geom(type)
    {}

    void TrianglesGeom::setPrimCount(int primCount)
    {
      throw std::runtime_error("setPrimCount only makes sense for user geoms");
    }

    void TrianglesGeom::setVertices(Buffer *vertices, int numVertices)
    {
      this->vertices = vertices ? (vec3f*)vertices->getDD() : nullptr;
      this->numVertices = numVertices;
    }

    void TrianglesGeom::setIndices(Buffer *indices, int numIndices)
    {
      this->indices = indices ? (vec3i*)indices->getDD() : nullptr;
      this->numIndices = numIndices;
    }

    // ------------------------------------------------------------------
    // user geoms
    // ------------------------------------------------------------------

    UserGeom::UserGeom(UserGeomType *type)
      : Geom(type)
    {}

    UserGeom::~UserGeom()
    {
      type->device->freeMem(primBounds);
    }

    void UserGeom::setPrimCount(int primCount)
    {
      this->primCount = primCount;
    }

    void UserGeom::setVertices(Buffer *vertices, int numVertices)
    {/*ignore*/}

    void UserGeom::setIndices(Buffer *indices, int numIndices)
    {/*ignore*/}

    void UserGeom::computeBounds()
    {
      Device *device = type->device;
      if (primCount > numPrimBoundsAllocated) {
        device->freeMem(primBounds);
        primBounds = (box3f*)device->allocMem(primCount*sizeof(box3f));
        numPrimBoundsAllocated = primCount;
      }
      if (primCount == 0) return;
      UserGeomType *ut = (UserGeomType *)type;
      ut->bounds(device,record->getProgramData(),primBounds,primCount);
      device->sync();
    }

  }
}
