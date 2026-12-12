// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/*! \file native/slang/cubql.slang.h Finding all primitives whose
    bounding box contains a given point, using a BVH built by cuBQL;
    slang version of what we need from cuBQL/bvh.h and
    cuBQL/traversal/fixedBoxQuery.h. Memory layouts in here MUST match
    those in cuBQL */

#include "rtcore/vulkan/slang/common.slang.h"

/*! gets called for each primitive that traversal finds */
interface IPrimVisitor {
  /*! returns whether to continue traversal */
  [mutating] bool visit(int primID);
};

static const int CUBQL_STACK_DEPTH = 64;

/*! cuBQL::BinaryBVH<float,3>::Node::Admin. For inner nodes (count==0)
    the offset points to the first of two children, for leaves it's the
    position in primIDs[] */
struct BVHAdmin {
  uint64_t bits;

  uint64_t offset() { return bits & 0xffffffffffffULL; }
  int      count()  { return int(bits >> 48); }
};

/*! cuBQL::BinaryBVH<float,3>::Node */
struct BVHNode {
  box3f    bounds;
  BVHAdmin admin;
};

/*! cuBQL::BinaryBVH<float,3> */
struct BinaryBVH {
  BVHNode *nodes;
  uint     numNodes;
  uint    *primIDs;
  uint     numPrims;
  uint     _pad;

  void forEachPrim<Visitor : IPrimVisitor>(vec3f P, inout Visitor visitor)
  {
    BVHAdmin stack[CUBQL_STACK_DEPTH];
    int      stackDepth = 0;
    BVHAdmin node = nodes[0].admin;
    while (true) {
      bool deadEnd = false;
      while (node.count() == 0) {
        const uint64_t ofs = node.offset();
        const BVHNode  n0  = nodes[ofs+0];
        const BVHNode  n1  = nodes[ofs+1];
        const bool     o0  = n0.bounds.contains(P);
        const bool     o1  = n1.bounds.contains(P);
        if (o0) {
          if (o1) stack[stackDepth++] = n1.admin;
          node = n0.admin;
        } else if (o1)
          node = n1.admin;
        else {
          deadEnd = true;
          break;
        }
      }
      if (!deadEnd) {
        const uint64_t ofs   = node.offset();
        const int      count = node.count();
        for (int i=0;i<count;i++)
          if (!visitor.visit(int(primIDs[ofs+i])))
            return;
      }
      if (stackDepth == 0)
        return;
      node = stack[--stackDepth];
    }
  }
};

/*! cuBQL::WideBVH<float,3,W>::Node::Child */
struct WideBVHChild {
  box3f    bounds;
  uint64_t bits;

  bool     valid()  { return (bits & 1) != 0; }
  uint64_t offset() { return (bits >> 1) & 0x1fffffffffffULL; }
  int      count()  { return int((bits >> 46) & 0xffff); }
};

/*! cuBQL::WideBVH<float,3,W> */
struct WideBVH<let W : int> {
  /*! cuBQL has this as an array of nodes with W children each */
  WideBVHChild *children;
  uint          numNodes;
  uint         *primIDs;
  uint          numPrims;
  uint          _pad;

  void forEachPrim<Visitor : IPrimVisitor>(vec3f P, inout Visitor visitor)
  {
    // each entry is the next (nodeID,childID) to look at
    uint2 stack[CUBQL_STACK_DEPTH];
    int   stackDepth = 0;
    uint2 current = uint2(0,0);
    while (true) {
      if (current.y == W) {
        if (stackDepth == 0) return;
        current = stack[--stackDepth];
        continue;
      }
      const WideBVHChild child
        = children[uint64_t(current.x)*W+current.y];
      current.y++;
      if (!child.valid() || !child.bounds.contains(P))
        continue;

      const uint64_t ofs   = child.offset();
      const int      count = child.count();
      if (count == 0) {
        if (current.y < W)
          stack[stackDepth++] = current;
        current = uint2(uint(ofs),0);
      } else {
        for (int i=0;i<count;i++)
          if (!visitor.visit(int(primIDs[ofs+i])))
            return;
      }
    }
  }
};
