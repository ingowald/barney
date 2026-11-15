// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0/

#pragma once

#include "rtcore/cudaCommon/Device.h"

namespace BARNEY_NS {
  namespace rtc {
  
    struct Geom;
    struct TraceInterface;
    
    typedef void (*BoundsKernel)(Device *device,
                                 const void *dd,
                                 box3f *boundsArray,
                                 int numPrims);
    typedef void (*IntersectProg)(TraceInterface &ti);
    typedef void (*AHProg)(TraceInterface &ti);
    typedef void (*CHProg)(TraceInterface &ti);
    /*! split trace: shade a recorded closest hit exactly once (resolve
        kernel only; never called during traversal) */
    typedef void (*ResolveProg)(TraceInterface &ti);
    
    struct GeomType
    {
      GeomType(Device *device, size_t sizeOfDD);
      virtual ~GeomType() = default;
      
      virtual Geom *createGeom() = 0;
               
      Device *const device;
      size_t  const sizeOfDD;
    };

    struct UserGeomType : public GeomType {
      UserGeomType(Device *device,
                   size_t sizeOfDD,
                   // BoundsProg bounds,
                   BoundsKernel bounds,
                   IntersectProg intersect,
                   AHProg ah,
                   CHProg ch);
      virtual ~UserGeomType() = default;
      Geom *createGeom() override;

      BoundsKernel const bounds;
      // BoundsProg const bounds;
      IntersectProg const intersect;
      AHProg const ah;
      CHProg const ch;
      /*! split trace support: 'kind' != 0 means the traverse-only kernel
          intersects this type without a function pointer, and 'resolve'
          shades its closest hit */
      ResolveProg resolve = 0;
      int         kind    = 0;
    };

    struct TrianglesGeomType : public GeomType {
      TrianglesGeomType(Device *device,
                        size_t sizeOfDD,
                        AHProg ah,
                        CHProg ch);
      virtual ~TrianglesGeomType() = default;
      Geom *createGeom() override;

      AHProg const ah;
      CHProg const ch;
      /*! split trace: shades an already accepted hit (no coverage) */
      ResolveProg resolve = 0;
    };
  }
}





