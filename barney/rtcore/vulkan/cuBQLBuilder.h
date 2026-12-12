// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/Device.h"
#include "cuBQL/bvh.h"
#include "cuBQL/builder/cpu.h"
#include <cstring>
#include <vector>

namespace BARNEY_NS {
  namespace rtc {

    /*! host-side build of a binary BVH */
    template<typename T, int D>
    inline void buildOnHost(cuBQL::BinaryBVH<T,D> &bvh,
                            const cuBQL::box_t<T,D> *boxes,
                            uint32_t numPrims)
    {
      cuBQL::cpu::spatialMedian(bvh,boxes,numPrims,cuBQL::BuildConfig());
    }

    /*! host-side build of a wide BVH. cuBQL's own host builder throws a
        "not yet implemented" for those, so we build a binary one, and
        then collapse that */
    template<typename T, int D, int W>
    inline void buildOnHost(cuBQL::WideBVH<T,D,W> &bvh,
                            const cuBQL::box_t<T,D> *boxes,
                            uint32_t numPrims)
    {
      using WideNode = typename cuBQL::WideBVH<T,D,W>::Node;
      std::vector<WideNode> nodes(1);
      memset((void *)nodes.data(),0,sizeof(WideNode));

      cuBQL::BinaryBVH<T,D> binary;
      if (numPrims > 0) {
        buildOnHost(binary,boxes,numPrims);

        struct Job { uint32_t wideNodeID; uint64_t binaryNodeID; };
        std::vector<Job> jobs = { { 0, 0 } };
        while (!jobs.empty()) {
          const Job job = jobs.back(); jobs.pop_back();

          // binary nodes that'll become children of this wide node; keep
          // on replacing inner nodes with their two children until full
          uint64_t children[W] = { job.binaryNodeID };
          int numChildren = 1;
          while (numChildren < W) {
            // open the node that has the largest bounds
            int bestChild = -1;
            T   bestSize  = T(0);
            for (int i=0;i<numChildren;i++) {
              const auto &node = binary.nodes[children[i]];
              if (node.admin.count > 0) continue;
              T size = T(0);
              for (int d=0;d<D;d++)
                size += node.bounds.upper[d]-node.bounds.lower[d];
              if (bestChild < 0 || size > bestSize) {
                bestChild = i;
                bestSize  = size;
              }
            }
            if (bestChild < 0) break;
            const uint64_t offset = binary.nodes[children[bestChild]].admin.offset;
            children[bestChild]     = offset+0;
            children[numChildren++] = offset+1;
          }

          for (int i=0;i<numChildren;i++) {
            const auto &node = binary.nodes[children[i]];
            uint64_t offset = node.admin.offset;
            if (node.admin.count == 0) {
              offset = nodes.size();
              nodes.emplace_back();
              memset((void *)&nodes.back(),0,sizeof(WideNode));
              jobs.push_back({ uint32_t(offset), children[i] });
            }
            auto &child = nodes[job.wideNodeID].children[i];
            child.bounds = node.bounds;
            child.valid  = 1;
            child.offset = offset;
            child.count  = node.admin.count;
          }
        }
      }

      // same memory management as cuBQL's host builders, so that
      // cuBQL::cpu::freeBVH() can free this
      bvh.numNodes = uint32_t(nodes.size());
      bvh.nodes    = new WideNode[nodes.size()];
      std::copy(nodes.begin(),nodes.end(),bvh.nodes);
      bvh.numPrims = binary.numPrims;
      bvh.primIDs  = binary.primIDs;
      binary.primIDs = nullptr;
      cuBQL::cpu::freeBVH(binary);
    }

    /*! cuBQL doesn't have a vulkan builder, so for the vulkan backend we
        build on the host, and upload the result. d_primBounds is a
        device address; on return all pointers in the bvh will be device
        addresses, too. */
    template<typename BVH>
    inline void buildCuBQL(Device *device,
                           BVH &bvh,
                           const box3f *d_primBounds,
                           uint32_t numPrims)
    {
      std::vector<box3f> primBounds(numPrims);
      device->copy(primBounds.data(),d_primBounds,
                   numPrims*sizeof(primBounds[0]));

      BVH hostBVH;
      buildOnHost(hostBVH,
                  (const cuBQL::box_t<float,3> *)primBounds.data(),
                  numPrims);

      bvh = hostBVH;
      size_t numBytes = hostBVH.numNodes*sizeof(*hostBVH.nodes);
      bvh.nodes = (decltype(bvh.nodes))device->allocMem(numBytes);
      device->copy(bvh.nodes,hostBVH.nodes,numBytes);
      numBytes = hostBVH.numPrims*sizeof(*hostBVH.primIDs);
      bvh.primIDs = (decltype(bvh.primIDs))device->allocMem(numBytes);
      device->copy(bvh.primIDs,hostBVH.primIDs,numBytes);

      cuBQL::cpu::freeBVH(hostBVH);
    }

  }
}
