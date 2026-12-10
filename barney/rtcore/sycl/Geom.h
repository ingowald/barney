// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/sycl/GeomType.h"
#include "rtcore/sycl/Buffer.h"

namespace BARNEY_NS {
  namespace rtc {

    struct Geom
    {
      Geom(GeomType *type);
      virtual ~Geom();

      /*! copies the program data ('DD') into the device record */
      void setDD(const void *dd);

      /*! only for user geoms */
      virtual void setPrimCount(int primCount) = 0;
      /*! can only get called on triangle type geoms */
      virtual void setVertices(Buffer *vertices, int numVertices) = 0;
      virtual void setIndices(Buffer *indices, int numIndices) = 0;

      GeomType   *const type;
      /*! device record (in USM memory), followed by program data */
      GeomRecord *record = 0;
    };

    struct TrianglesGeom : public Geom
    {
      TrianglesGeom(TrianglesGeomType *type);

      void setPrimCount(int primCount) override;
      void setVertices(Buffer *vertices, int numVertices) override;
      void setIndices(Buffer *indices, int numIndices) override;

      int    numVertices = 0;
      int    numIndices  = 0;
      vec3f *vertices    = 0;
      vec3i *indices     = 0;
    };

    struct UserGeom : public Geom
    {
      UserGeom(UserGeomType *type);
      virtual ~UserGeom();

      void setPrimCount(int primCount) override;
      void setVertices(Buffer *vertices, int numVertices) override;
      void setIndices(Buffer *indices, int numIndices) override;

      /*! (re-)computes primBounds[] by running the bounds kernel */
      void computeBounds();

      int    primCount  = 0;
      /*! per-prim bounds, in USM memory; computed on the device by
          the geom type's bounds kernel, then read on the host by
          embree's bvh builder */
      box3f *primBounds = 0;
      int    numPrimBoundsAllocated = 0;
    };

  }
}
