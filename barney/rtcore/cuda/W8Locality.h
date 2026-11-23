// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! w8: data locality of the per-hit triangle data.

    BARNEY_W8_SOUPHIT 1: the triangle soup (triV, (v0,e1,e2) per BVH prim
    slot, DFS order since w5a) carries the prim record in its w words
    (v0.w = geomID, e1.w = primID; e2.w stays 0 for the leaf-batch tie,
    see BARNEY_WIDE_LEAF_TIE). In fused (deferred-resolve) frames the
    triangles-only traversal then records the soup slot instead of the
    primID (hit record primID = slot, geomID | W8_SOUP_FLAG; shadow rays
    with terminateOnHit skip the geomID load) and the fused shade kernel
    reads v0/e1/e2 from the slot the traversal just tested, instead of
    prims[slot] (trace) + indices[primID] + three vertices (shade). The
    hit record keeps its 24-B layout; m8 / non-fused frames never see the
    flag (TraceInterface::soupHits is set only when deferResolve). */
#pragma once

#ifndef BARNEY_W8_SOUPHIT
# define BARNEY_W8_SOUPHIT 1
#endif
#define W8_SOUP_FLAG 0x40000000
/*! with W8_SOUP_FLAG: an occlusion (terminateOnHit) hit; the shade
    reads nothing but primID >= 0 */
#define W8_OCC_FLAG  0x20000000
/*! fused shade: issue the soup loads right after the ray loads
    (predicated volatile loads) instead of inside the resolve */
/*! per-candidate filters (m13: stochastic coverage, cut plane) take the
    prim record from the soup slot's w words instead of prims[] */
#ifndef BARNEY_W8_FILTERIDS
# define BARNEY_W8_FILTERIDS 1
#endif
/*! non-fused frames: the triangles-only traversal's hit record takes
    the real prim record from the soup slot's w words, not prims[]
    (when the group has a soup; triSoup=off keeps prims[]) */
#ifndef BARNEY_W8_EPIIDS
# define BARNEY_W8_EPIIDS 1
#endif
#ifndef BARNEY_W8_EARLY
# define BARNEY_W8_EARLY 1
#endif
