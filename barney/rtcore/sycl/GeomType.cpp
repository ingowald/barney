// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/sycl/GeomType.h"
#include "rtcore/sycl/Geom.h"

namespace BARNEY_NS {
  namespace rtc {

    GeomType::GeomType(Device *device,
                       size_t  sizeOfDD,
                       AHProg  ah,
                       CHProg  ch)
      : device(device),
        sizeOfDD(sizeOfDD),
        ah(ah),
        ch(ch)
    {}

    TrianglesGeomType::TrianglesGeomType(Device *device,
                                         size_t  sizeOfDD,
                                         AHProg  ah,
                                         CHProg  ch)
      : GeomType(device,sizeOfDD,ah,ch)
    {}

    UserGeomType::UserGeomType(Device       *device,
                               size_t        sizeOfDD,
                               BoundsKernel  bounds,
                               IntersectProg intersect,
                               AHProg        ah,
                               CHProg        ch)
      : GeomType(device,sizeOfDD,ah,ch),
        bounds(bounds),
        intersect(intersect)
    {}

    Geom *TrianglesGeomType::createGeom()
    { return new TrianglesGeom(this); }

    Geom *UserGeomType::createGeom()
    { return new UserGeom(this); }

  }
}
