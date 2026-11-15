// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Cluster BLAS for the tensor-core trace kernel (split trace mode 6).

   A triangle group gets a second BVH whose leaves are clusters of up to
   CLUSTER_SIZE triangles. Per cluster we store
   - a local frame (center, 1/half-extent) in which all coordinates are
     O(1), so FP16 rounding is bounded relative to the cluster,
   - each triangle's three edges as Plucker columns [M = a x b, D = b - a,
     bias, bias'] in FP16, pre-swizzled into mma.m16n8k8 B-fragment order,
   - a conservative margin 'eps' covering FP16 input rounding,
   - the triangles' object-space FP32 vertices, contiguous, so exact
     refinement needs no prim -> SBT -> index -> vertex chain.
   The ray side is a row [d^, o_local x d^, 1, 0]; ray x edge = Plucker
   side value; a ray passes a triangle iff its three sides share a sign. */
#pragma once

#include "rtcore/cudaCommon/Device.h"
#include <cuBQL/bvh.h>

namespace BARNEY_NS {
  namespace rtc {

    enum { CLUSTER_SIZE = 64, CLUSTER_GROUPS = CLUSTER_SIZE/8 };

    struct ClusterHeader {
      vec3f center;
      float scale;     // local = (object - center) * scale
      int   numTris;   // in ceil(numTris/8) groups of 8 triangles
      int   slotOfs;   // first slot (= cluster * CLUSTER_SIZE)
      float eps;       // conservative Plucker margin, local units
      /*! additional margin per unit of ray-origin distance (local
          units): FP32 error of o_local x d grows with |o_local| */
      float epsPerDist;
    };

    /*! device-visible cluster BLAS of one triangle group (all zero when
        not built) */
    struct ClusterBLAS {
      /*! cuBQL binary BVH over the triangles; leaves have admin.offset =
          cluster index and admin.count = triangle count */
      const cuBQL::bvh3f::Node *nodes;
      const ClusterHeader      *headers;
      /*! [cluster][group][edge][lane] half2 B-fragments */
      const uint32_t           *frag;
      /*! [slot*3 + k] object-space vertices (w unused) */
      const float4             *triV;
      /*! per slot: (geomID, primID); primID < 0 for padding */
      const int2               *slotPrim;
      int                       numClusters;
    };

  }
}
