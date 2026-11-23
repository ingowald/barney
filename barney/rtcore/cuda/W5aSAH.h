// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! w5a: barney-local copy of cuBQL's binned SAH builder
    (cuBQL/builder/cuda/sah_builder.h) for the triangle BLAS, with
    - a compile-time bin count NB (cuBQL: 16), and
    - an optional outlier split at the root: primitives whose box half
      area exceeds outlierFrac x the scene box's half area (e.g. the two
      ground-plane triangles of the blobs mesh, whose centroids bin with
      the blob bottoms so their scene-sized box inflates a whole chain of
      nodes) go into the root's first child, everything else into the
      second; both are then built as usual.
    Everything else (binning on centroids, the split selection, leaf
    rules, the prim sort, the final refit) is cuBQL's code unchanged. */

#pragma once

#include "cuBQL/builder/cuda/sm_builder.h"

namespace cuBQL {
  namespace w5aSAH {
    using ::cuBQL::gpuBuilder_impl::AtomicBox;
    using ::cuBQL::gpuBuilder_impl::PrimState;
    using ::cuBQL::gpuBuilder_impl::NodeState;
    using ::cuBQL::gpuBuilder_impl::BuildState;
    using ::cuBQL::gpuBuilder_impl::OPEN_NODE;
    using ::cuBQL::gpuBuilder_impl::DONE_NODE;
    using ::cuBQL::gpuBuilder_impl::OPEN_BRANCH;
    using ::cuBQL::gpuBuilder_impl::_ALLOC;
    using ::cuBQL::gpuBuilder_impl::_FREE;

    typedef box_t<float,3> box3;

    struct CUBQL_ALIGN(16) TempNode {
      union {
        struct {
          AtomicBox<box3> centBounds;
          uint32_t        count;
          uint32_t        unused;
        } openBranch;
        struct {
          AtomicBox<box3> centBounds;
          uint32_t offset;
          int8_t   dim;
          int8_t   bin;
          int32_t  atomicSideDeciderBits;
        } openNode;
        struct {
          uint32_t offset;
          uint32_t count;
          uint32_t unused[2];
        } doneNode;
      };
    };

    template<int NB>
    struct SAHBins {
      enum { numBins = NB };
      struct {
        struct CUBQL_ALIGN(16) {
          AtomicBox<box3> bounds;
          int   count;
        } bins[numBins];
      } dims[3];
    };

    inline __device__ float w5aArea(const box3 &b)
    {
      const float dx = b.upper.x-b.lower.x, dy = b.upper.y-b.lower.y,
        dz = b.upper.z-b.lower.z;
      return dx*dy+dy*dz+dz*dx;
    }

    template<int NB>
    inline __device__
    void evaluateSAH(int &splitDim, int &splitBin, const SAHBins<NB> &sah,
                     int maxAllowedLeafSize)
    {
      float bestCost = CUBQL_INF;
      float rAreas[NB];
      for (int d=0;d<3;d++) {
        box3 box; box.set_empty();
        int rCount = 0;
        for (int b=NB-1;b>=0;--b) {
          auto bin = sah.dims[d].bins[b];
          grow(box,bin.bounds.make_box());
          rCount += bin.count;
          rAreas[b] = surfaceArea(box);
        }
        const float leafCost = rAreas[0] * rCount;
        if (leafCost < bestCost && rCount <= maxAllowedLeafSize) {
          bestCost = leafCost;
          splitDim = -1;
        }
        box.set_empty();
        int lCount = 0;
        for (int b=0;b<NB;b++) {
          float rArea = rAreas[b];
          float lArea = surfaceArea(box);
          if (lCount>0 && rCount>0) {
            float cost = lArea*lCount+rArea*rCount;
            if (cost < bestCost) {
              bestCost = cost;
              splitDim = d;
              splitBin = b;
            }
          }
          auto bin = sah.dims[d].bins[b];
          grow(box,bin.bounds.make_box());
          lCount += bin.count;
          rCount -= bin.count;
        }
      }
    }

    __global__ void initState(BuildState *buildState, NodeState *nodeStates,
                              TempNode *nodes, int outlier)
    {
      nodeStates[1]            = DONE_NODE;
      nodes[1].doneNode.offset = 0;
      nodes[1].doneNode.count  = 0;
      if (!outlier) {
        buildState->numNodes = 2;
        nodeStates[0]             = OPEN_BRANCH;
        nodes[0].openBranch.count = 0;
        nodes[0].openBranch.centBounds.set_empty();
        return;
      }
      // root = inner node over children 2 (outliers) and 3 (the rest)
      buildState->numNodes = 4;
      nodeStates[0] = DONE_NODE;
      nodes[0].doneNode.offset = 2;
      nodes[0].doneNode.count  = 0;
      for (int c = 2; c < 4; c++) {
        nodeStates[c] = OPEN_BRANCH;
        nodes[c].openBranch.count = 0;
        nodes[c].openBranch.centBounds.set_empty();
      }
    }

    /*! scene box (warp-reduced, one atomic per warp) and the number of
        prims above the outlier threshold (second pass, thresh > 0) */
    __global__ void sceneBoxAndOutliers(AtomicBox<box3> *scene, int *numLarge,
                                        const box3 *primBoxes, uint32_t numPrims,
                                        float thresh)
    {
      const uint32_t primID = threadIdx.x+blockIdx.x*blockDim.x;
      box3 b; b.set_empty();
      if (primID < numPrims) {
        const box3 p = primBoxes[primID];
        if (p.get_lower(0) <= p.get_upper(0)) b = p;
      }
      if (thresh > 0.f) {
        if (primID < numPrims && b.lower.x <= b.upper.x && w5aArea(b) > thresh)
          atomicAdd(numLarge,1);
        return;
      }
      for (int o = 16; o > 0; o >>= 1) {
        b.lower.x = fminf(b.lower.x,__shfl_xor_sync(~0u,b.lower.x,o));
        b.lower.y = fminf(b.lower.y,__shfl_xor_sync(~0u,b.lower.y,o));
        b.lower.z = fminf(b.lower.z,__shfl_xor_sync(~0u,b.lower.z,o));
        b.upper.x = fmaxf(b.upper.x,__shfl_xor_sync(~0u,b.upper.x,o));
        b.upper.y = fmaxf(b.upper.y,__shfl_xor_sync(~0u,b.upper.y,o));
        b.upper.z = fmaxf(b.upper.z,__shfl_xor_sync(~0u,b.upper.z,o));
      }
      if ((threadIdx.x & 31) == 0 && b.lower.x <= b.upper.x)
        atomic_grow(*scene,b);
    }

    __global__ void sceneBoxInit(AtomicBox<box3> *scene) { scene->set_empty(); }
    __global__ void sceneBoxArea(const AtomicBox<box3> *scene, float *area)
    { *area = w5aArea(scene->make_box()); }

    __global__ void initPrims(TempNode *nodes, PrimState *primState,
                              const box3 *primBoxes, uint32_t numPrims,
                              float thresh)
    {
      const int primID = threadIdx.x+blockIdx.x*blockDim.x;
      if (primID >= numPrims) return;
      auto &me = primState[primID];
      me.primID = primID;
      const box3 box = primBoxes[primID];
      if (box.get_lower(0) <= box.get_upper(0)) {
        const int n = thresh > 0.f ? (w5aArea(box) > thresh ? 2 : 3) : 0;
        me.nodeID = n;
        me.done   = false;
        atomicAdd(&nodes[n].openBranch.count,1);
        atomic_grow(nodes[n].openBranch.centBounds,box.center());
      } else {
        me.nodeID = (uint32_t)-1;
        me.done   = true;
      }
    }

    template<int NB>
    __global__ void binPrims(SAHBins<NB> *sahBins, int sahNodeBegin, int sahNodeEnd,
                             TempNode *nodes, PrimState *primState,
                             const box3 *primBoxes, uint32_t numPrims)
    {
      const int primID = threadIdx.x+blockIdx.x*blockDim.x;
      if (primID >= numPrims) return;
      auto ps = primState[primID];
      if (ps.done) return;
      int nodeID = ps.nodeID;
      if (nodeID < sahNodeBegin || nodeID >= sahNodeEnd) return;
      const box3 primBox = primBoxes[primID];
      auto &sah = sahBins[nodeID-sahNodeBegin];
      box3 centBounds = nodes[nodeID].openBranch.centBounds.make_box();
#pragma unroll 3
      for (int d=0;d<3;d++) {
        int bin = 0;
        float lo = centBounds.get_lower(d);
        float hi = centBounds.get_upper(d);
        if (hi > lo) {
          float prim_d = 0.5f*(primBox.get_lower(d)+primBox.get_upper(d));
          float rel = (prim_d - lo) / (hi - lo + 1e-20f);
          bin = int(rel*(int)NB);
          bin = max(0,min((int)NB-1,bin));
        }
        auto &myBin = sah.dims[d].bins[bin];
        atomic_grow(myBin.bounds,primBox);
        atomicAdd(&myBin.count,1);
      }
    }

    __global__ void closeOpenNodes(NodeState *nodeStates, TempNode *nodes, int numNodes)
    {
      const int nodeID = threadIdx.x+blockIdx.x*blockDim.x;
      if (nodeID >= numNodes) return;
      NodeState &nodeState = nodeStates[nodeID];
      if (nodeState == DONE_NODE) return;
      if (nodeState == OPEN_NODE) {
        nodeState   = DONE_NODE;
        int offset  = nodes[nodeID].openNode.offset;
        auto &done  = nodes[nodeID].doneNode;
        done.count  = 0;
        done.offset = offset;
      }
    }

    template<int NB>
    __global__ void selectSplits(BuildState *buildState, SAHBins<NB> *sahBins,
                                 int sahNodeBegin, int sahNodeEnd,
                                 NodeState *nodeStates, TempNode *nodes,
                                 BuildConfig buildConfig)
    {
      const int nodeID = sahNodeBegin + threadIdx.x+blockIdx.x*blockDim.x;
      if (nodeID == 1) return;
      if (nodeID < sahNodeBegin || nodeID >= sahNodeEnd) return;
      NodeState &nodeState = nodeStates[nodeID];
      auto in = nodes[nodeID].openBranch;
      auto &sah = sahBins[nodeID-sahNodeBegin];
      int splitDim = -1;
      int splitBin;
      if (in.count > buildConfig.makeLeafThreshold)
        evaluateSAH<NB>(splitDim,splitBin,sah,buildConfig.maxAllowedLeafSize);
      bool makeLeaf = (splitDim < 0) && (in.count <= buildConfig.maxAllowedLeafSize);
      if (makeLeaf) {
        nodeState   = DONE_NODE;
        auto &done  = nodes[nodeID].doneNode;
        done.count  = in.count;
        done.offset = (uint32_t)-1;
      } else {
        nodeState = OPEN_NODE;
        auto &open      = nodes[nodeID].openNode;
        open.dim = splitDim;
        open.bin = splitBin;
        open.centBounds = in.centBounds;
        open.offset = atomicAdd(&buildState->numNodes,2);
#pragma unroll
        for (int side=0;side<2;side++) {
          const int childID = open.offset+side;
          auto &child = nodes[childID].openBranch;
          child.centBounds.set_empty();
          child.count         = 0;
          nodeStates[childID] = OPEN_BRANCH;
        }
      }
    }

    template<int NB>
    __global__ void updatePrims(NodeState *nodeStates, TempNode *nodes,
                                PrimState *primStates, const box3 *primBoxes,
                                int numPrims)
    {
      const int primID = threadIdx.x+blockIdx.x*blockDim.x;
      if (primID >= numPrims) return;
      auto &me = primStates[primID];
      if (me.done) return;
      auto ns = nodeStates[me.nodeID];
      if (ns == DONE_NODE) { me.done = true; return; }
      auto open = nodes[me.nodeID].openNode;
      const box3 primBox = primBoxes[me.primID];
      int side = -1;
      if (open.dim == -1) {
        side = atomicAdd(&nodes[me.nodeID].openNode.atomicSideDeciderBits,1u)&1;
      } else {
        const int d = open.dim;
        float lo = open.centBounds.get_lower(d);
        float hi = open.centBounds.get_upper(d);
        float prim_d = 0.5f*(primBox.get_lower(d)+primBox.get_upper(d));
        float rel = (prim_d - lo) / (hi - lo + 1e-20f);
        int prim_bin = int(rel*(int)NB);
        prim_bin = max(0,min((int)NB-1,prim_bin));
        side = (prim_bin >= open.bin);
      }
      int newNodeID = open.offset+side;
      auto &myBranch = nodes[newNodeID].openBranch;
      atomicAdd(&myBranch.count,1);
      atomic_grow(myBranch.centBounds,primBox.center());
      me.nodeID = newNodeID;
    }

    __global__ void writePrimsAndLeafOffsets(TempNode *nodes, uint32_t *bvhItemList,
                                             PrimState *primStates, int numPrims)
    {
      const int offset = threadIdx.x+blockIdx.x*blockDim.x;
      if (offset >= numPrims) return;
      auto &ps = primStates[offset];
      bvhItemList[offset] = ps.primID;
      if ((int)ps.nodeID < 0) return;
      auto &node = nodes[ps.nodeID];
      atomicMin(&node.doneNode.offset,offset);
    }

    template<int NB>
    __global__ void clearBins(SAHBins<NB> *sahBins, int numActive)
    {
      const int tid = threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= numActive) return;
      for (int d=0;d<3;d++)
        for (int b=0;b<NB;b++) {
          auto &mine = sahBins[tid].dims[d].bins[b];
          mine.count = 0;
          mine.bounds.set_empty();
        }
    }

    __global__ void writeNodes(BinaryBVH<float,3>::Node *finalNodes,
                               TempNode *tempNodes, int numNodes)
    {
      const int nodeID = threadIdx.x+blockIdx.x*blockDim.x;
      if (nodeID >= numNodes) return;
      finalNodes[nodeID].admin.offset = tempNodes[nodeID].doneNode.offset;
      finalNodes[nodeID].admin.count  = tempNodes[nodeID].doneNode.count;
    }

    /*! returns the number of outlier prims split off at the root (0: none) */
    template<int NB>
    inline int build(BinaryBVH<float,3> &bvh, const box3 *boxes, uint32_t _numPrims,
                     BuildConfig buildConfig, cudaStream_t s,
                     GpuMemoryResource &memResource, float outlierFrac)
    {
      int numPrims = _numPrims;
      TempNode    *tempNodes  = 0;
      NodeState   *nodeStates = 0;
      PrimState   *primStates = 0;
      BuildState  *buildState = 0;
      SAHBins<NB> *sahBins    = 0;
      int maxActiveSAHs = 4+numPrims/(8*NB);
      _ALLOC(tempNodes,2*numPrims+2,s,memResource);
      _ALLOC(nodeStates,2*numPrims+2,s,memResource);
      _ALLOC(primStates,numPrims,s,memResource);
      _ALLOC(buildState,1,s,memResource);
      _ALLOC(sahBins,maxActiveSAHs,s,memResource);

      // outlier split at the root
      float thresh = 0.f;
      int numLarge = 0;
      if (outlierFrac > 0.f && numPrims > 2) {
        AtomicBox<box3> *scene = 0; int *d_cnt = 0; float *d_area = 0;
        _ALLOC(scene,1,s,memResource);
        _ALLOC(d_cnt,1,s,memResource);
        _ALLOC(d_area,1,s,memResource);
        sceneBoxInit<<<1,1,0,s>>>(scene);
        CUBQL_CUDA_CALL(MemsetAsync(d_cnt,0,sizeof(int),s));
        sceneBoxAndOutliers<<<divRoundUp(numPrims,128),128,0,s>>>
          (scene,d_cnt,boxes,numPrims,0.f);
        sceneBoxArea<<<1,1,0,s>>>(scene,d_area);
        float sceneArea = 0.f;
        CUBQL_CUDA_CALL(MemcpyAsync(&sceneArea,d_area,sizeof(float),cudaMemcpyDeviceToHost,s));
        CUBQL_CUDA_CALL(StreamSynchronize(s));
        thresh = outlierFrac*sceneArea;
        sceneBoxAndOutliers<<<divRoundUp(numPrims,128),128,0,s>>>
          (scene,d_cnt,boxes,numPrims,thresh);
        CUBQL_CUDA_CALL(MemcpyAsync(&numLarge,d_cnt,sizeof(int),cudaMemcpyDeviceToHost,s));
        CUBQL_CUDA_CALL(StreamSynchronize(s));
        _FREE(scene,s,memResource);
        _FREE(d_cnt,s,memResource);
        _FREE(d_area,s,memResource);
        // only a few huge prims (a ground plane), never a real partition
        if (numLarge == 0 || numLarge > 64 || numLarge > numPrims/16) { numLarge = 0; thresh = 0.f; }
      }

      initState<<<1,1,0,s>>>(buildState,nodeStates,tempNodes,numLarge > 0);
      initPrims<<<divRoundUp(numPrims,1024),1024,0,s>>>
        (tempNodes,primStates,boxes,numPrims,thresh);

      int numDone = numLarge > 0 ? 2 : 0;
      int numNodes = 0;
      while (true) {
        CUBQL_CUDA_CALL(MemcpyAsync(&numNodes,&buildState->numNodes,
                                    sizeof(numNodes),cudaMemcpyDeviceToHost,s));
        CUBQL_CUDA_CALL(StreamSynchronize(s));
        if (numNodes == numDone) break;
        if (numDone > 0)
          closeOpenNodes<<<divRoundUp(numDone,1024),1024,0,s>>>
            (nodeStates,tempNodes,numDone);
        const int openBegin = numDone;
        const int openEnd   = numNodes;
        for (int sahBegin=openBegin;sahBegin<openEnd;sahBegin+=maxActiveSAHs) {
          const int sahEnd = std::min(sahBegin+maxActiveSAHs,openEnd);
          const int numSAH = sahEnd-sahBegin;
          clearBins<NB><<<divRoundUp(numSAH,32),32,0,s>>>(sahBins,numSAH);
          binPrims<NB><<<divRoundUp(numPrims,128),128,0,s>>>
            (sahBins,sahBegin,sahEnd,tempNodes,primStates,boxes,numPrims);
          selectSplits<NB><<<divRoundUp(numSAH,32),32,0,s>>>
            (buildState,sahBins,sahBegin,sahEnd,nodeStates,tempNodes,buildConfig);
        }
        numDone = numNodes;
        updatePrims<NB><<<divRoundUp(numPrims,1024),1024,0,s>>>
          (nodeStates,tempNodes,primStates,boxes,numPrims);
      }

      uint8_t   *d_temp_storage = NULL;
      size_t     temp_storage_bytes = 0;
      PrimState *sortedPrimStates;
      _ALLOC(sortedPrimStates,numPrims,s,memResource);
      auto rc =
        cub::DeviceRadixSort::SortKeys((void*&)d_temp_storage, temp_storage_bytes,
                                       (uint64_t*)primStates,
                                       (uint64_t*)sortedPrimStates,
                                       numPrims,32,64,s);
      _ALLOC(d_temp_storage,temp_storage_bytes,s,memResource);
      rc =
        cub::DeviceRadixSort::SortKeys((void*&)d_temp_storage, temp_storage_bytes,
                                       (uint64_t*)primStates,
                                       (uint64_t*)sortedPrimStates,
                                       numPrims,32,64,s);
      rc = rc;
      CUBQL_CUDA_CALL(StreamSynchronize(s));
      _FREE(d_temp_storage,s,memResource);

      bvh.numPrims = numPrims;
      _ALLOC(bvh.primIDs,numPrims,s,memResource);
      writePrimsAndLeafOffsets<<<divRoundUp(numPrims,1024),1024,0,s>>>
        (tempNodes,bvh.primIDs,sortedPrimStates,numPrims);

      bvh.numNodes = numNodes;
      _ALLOC(bvh.nodes,numNodes,s,memResource);
      writeNodes<<<divRoundUp(numNodes,1024),1024,0,s>>>
        (bvh.nodes,tempNodes,numNodes);
      CUBQL_CUDA_CALL(StreamSynchronize(s));
      _FREE(sortedPrimStates,s,memResource);
      _FREE(tempNodes,s,memResource);
      _FREE(nodeStates,s,memResource);
      _FREE(primStates,s,memResource);
      _FREE(buildState,s,memResource);
      _FREE(sahBins,s,memResource);

      cuBQL::cuda::refit(bvh,boxes,s,memResource);
      return numLarge;
    }


    // ==================================================================
    // treelet restructuring (Karras & Aila 2013, "Fast parallel
    // construction of high-quality bounding volume hierarchies"): per
    // inner node, bottom-up, the treelet of up to 7 leaves (grown by
    // opening the largest-area child) gets the topology with the least
    // sum of inner-node areas (exact DP over the 127 leaf subsets). cuBQL
    // keeps siblings in pairs (offset, offset+1), so the treelet's inner
    // nodes keep their pair slots and only the records move. Afterwards
    // the prims are renumbered in DFS order so every subtree's prims are
    // contiguous again (the wide collapse merges only contiguous leaves).
    // ==================================================================
    typedef BinaryBVH<float,3>::Node BNode;

    inline __device__ BNode ldNode(const BNode *p)
    {
      BNode r;
      ((uint4 *)&r)[0] = __ldcg((const uint4 *)p);
      ((uint4 *)&r)[1] = __ldcg((const uint4 *)p + 1);
      return r;
    }
    inline __device__ void stNode(BNode *p, const BNode &v)
    {
      __stcg((uint4 *)p,((const uint4 *)&v)[0]);
      __stcg((uint4 *)p + 1,((const uint4 *)&v)[1]);
    }

    /*! parent pointers; isLeaf (optional) snapshots which slots hold
        leaves *before* a restructure pass moves records around (a thread
        must not start at a slot that became a leaf during the pass) */
    __global__ void tlParents(const BNode *nodes, int numNodes, uint32_t *parent,
                              uint8_t *isLeaf = 0)
    {
      const int i = threadIdx.x+blockIdx.x*blockDim.x;
      if (i >= numNodes) return;
      if (isLeaf) isLeaf[i] = (i != 1 && nodes[i].admin.count != 0);
      if (i == 1 || nodes[i].admin.count != 0) return;
      const uint32_t c = (uint32_t)nodes[i].admin.offset;
      parent[c] = i; parent[c+1] = i;
    }

    inline __device__ box3 tlUnion(const box3 *lb, int S)
    {
      box3 b; b.set_empty();
      for (int i = 0; i < 7; i++) if (S & (1<<i)) grow(b,lb[i]);
      return b;
    }

    __global__ void tlRestructure(BNode *nodes, int numNodes, const uint32_t *parent,
                                  uint32_t *arrived, unsigned long long *numChanged,
                                  const uint8_t *isLeaf)
    {
      int n = threadIdx.x+blockIdx.x*blockDim.x;
      if (n >= numNodes || !isLeaf[n]) return;
      while (true) {
        const uint32_t p = parent[n];
        if (p == 0xffffffffu) return;
        __threadfence();
        if (atomicAdd(&arrived[p],1u) == 0) return;
        __threadfence();
        // ---- grow the treelet
        int L[7], I[6], nL = 0, nI = 0;
        BNode lrec[7];
        const BNode P = ldNode(nodes+p);
        I[nI++] = p;
        L[nL] = (int)P.admin.offset;   lrec[nL] = ldNode(nodes+L[nL]); nL++;
        L[nL] = (int)P.admin.offset+1; lrec[nL] = ldNode(nodes+L[nL]); nL++;
        while (nL < 7) {
          int best = -1; float bestA = -1.f;
          for (int k = 0; k < nL; k++)
            if (lrec[k].admin.count == 0) {
              const float a = w5aArea(lrec[k].bounds);
              if (a > bestA) { bestA = a; best = k; }
            }
          if (best < 0) break;
          const BNode open = lrec[best];
          I[nI++] = L[best];
          const int c = (int)open.admin.offset;
          L[best] = c;   lrec[best] = ldNode(nodes+c);
          L[nL] = c+1;   lrec[nL] = ldNode(nodes+c+1); nL++;
        }
        if (nL >= 3) {
          box3 lb[7];
          for (int k = 0; k < 7; k++) { if (k < nL) lb[k] = lrec[k].bounds; else lb[k].set_empty(); }
          // current cost: areas of the treelet's inner nodes
          float cur = 0.f;
          {
            cur += w5aArea(P.bounds);
            for (int j = 1; j < nI; j++) cur += w5aArea(ldNode(nodes+I[j]).bounds);
          }
          const int full = (1<<nL)-1;
          float c[128]; uint8_t part[128];
          for (int S = 1; S <= full; S++) {
            if ((S & (S-1)) == 0) { c[S] = 0.f; continue; }
            const int low = S & -S;
            float best = CUBQL_INF; int bp = low;
            for (int Q = (S-1)&S; Q; Q = (Q-1)&S)
              if (Q & low) {
                const float v = c[Q] + c[S^Q];
                if (v < best) { best = v; bp = Q; }
              }
            c[S] = w5aArea(tlUnion(lb,S)) + best;
            part[S] = (uint8_t)bp;
          }
          if (c[full] < cur*(1.f-1e-5f)) {
            int slots[6];
            for (int j = 0; j < nI; j++)
              slots[j] = (int)(j == 0 ? P.admin.offset : ldNode(nodes+I[j]).admin.offset);
            int stS[8], stX[8], sp = 0, ns = 0;
            stS[sp] = full; stX[sp] = p; sp++;
            while (sp > 0) {
              --sp;
              const int S = stS[sp], x = stX[sp];
              const int A = part[S], B = S ^ A;
              const int sl = slots[ns++];
              BNode r;
              r.bounds = tlUnion(lb,S);
              r.admin.offset = sl; r.admin.count = 0;
              stNode(nodes+x,r);
              const int ch[2] = { A, B };
              for (int k = 0; k < 2; k++) {
                const int C = ch[k];
                if ((C & (C-1)) == 0) stNode(nodes+sl+k,lrec[__ffs(C)-1]);
                else { stS[sp] = C; stX[sp] = sl+k; sp++; }
              }
            }
            atomicAdd(numChanged,1ull);
          }
        }
        __threadfence();
        n = p;
      }
    }

    __global__ void tlCount(const BNode *nodes, int numNodes, const uint32_t *parent,
                            uint32_t *arrived, uint32_t *N)
    {
      int n = threadIdx.x+blockIdx.x*blockDim.x;
      if (n >= numNodes || n == 1 || nodes[n].admin.count == 0) return;
      __stcg(N+n,(uint32_t)nodes[n].admin.count);
      while (true) {
        const uint32_t p = parent[n];
        if (p == 0xffffffffu) return;
        __threadfence();
        if (atomicAdd(&arrived[p],1u) == 0) return;
        __threadfence();
        const uint32_t c = (uint32_t)nodes[p].admin.offset;
        __stcg(N+p,__ldcg(N+c)+__ldcg(N+c+1));
        n = p;
      }
    }

    __global__ void tlAssign(BNode *nodes, const uint32_t *N, uint32_t *start,
                             const int *in, int nIn, int *out, int *nOut,
                             const uint32_t *oldIDs, uint32_t *newIDs)
    {
      const int i = threadIdx.x+blockIdx.x*blockDim.x;
      if (i >= nIn) return;
      const int x = in[i];
      const uint32_t s = start[x];
      BNode &nd = nodes[x];
      if (nd.admin.count) {
        const uint32_t o = (uint32_t)nd.admin.offset;
        for (uint32_t k = 0; k < (uint32_t)nd.admin.count; k++) newIDs[s+k] = oldIDs[o+k];
        nd.admin.offset = s;
      } else {
        const uint32_t c = (uint32_t)nd.admin.offset;
        start[c] = s; start[c+1] = s + N[c];
        const int slot = atomicAdd(nOut,2);
        out[slot] = c; out[slot+1] = c+1;
      }
    }

    /*! returns the number of restructured treelets over all passes */
    inline unsigned long long treeletOptimize(BinaryBVH<float,3> &bvh, int passes, bool dfs,
                                              cudaStream_t s, GpuMemoryResource &mr)
    {
      const int numNodes = (int)bvh.numNodes;
      if (numNodes < 3) return 0;
      uint32_t *parent = 0, *arrived = 0;
      unsigned long long *d_changed = 0, changed = 0, total = 0;
      _ALLOC(parent,numNodes,s,mr);
      _ALLOC(arrived,numNodes,s,mr);
      _ALLOC(d_changed,1,s,mr);
      uint8_t *isLeaf = 0;
      if (passes > 0) _ALLOC(isLeaf,numNodes,s,mr);
      for (int pass = 0; pass < passes; pass++) {
        CUBQL_CUDA_CALL(MemsetAsync(parent,0xff,numNodes*sizeof(uint32_t),s));
        CUBQL_CUDA_CALL(MemsetAsync(arrived,0,numNodes*sizeof(uint32_t),s));
        CUBQL_CUDA_CALL(MemsetAsync(d_changed,0,sizeof(*d_changed),s));
        tlParents<<<divRoundUp(numNodes,256),256,0,s>>>(bvh.nodes,numNodes,parent,isLeaf);
        tlRestructure<<<divRoundUp(numNodes,128),128,0,s>>>
          (bvh.nodes,numNodes,parent,arrived,d_changed,isLeaf);
        CUBQL_CUDA_CALL(MemcpyAsync(&changed,d_changed,sizeof(changed),cudaMemcpyDeviceToHost,s));
        CUBQL_CUDA_CALL(StreamSynchronize(s));
        total += changed;
        if (!changed) break;
      }
      if (isLeaf) _FREE(isLeaf,s,mr);
      if (!dfs) {
        _FREE(parent,s,mr); _FREE(arrived,s,mr); _FREE(d_changed,s,mr);
        return total;
      }
      // prims in DFS order (cuBQL numbers them by leaf creation order)
      uint32_t *N = 0, *start = 0, *newIDs = 0;
      int *fr[2] = {0,0}, *d_n = 0;
      _ALLOC(N,numNodes,s,mr);
      _ALLOC(start,numNodes,s,mr);
      _ALLOC(newIDs,bvh.numPrims,s,mr);
      _ALLOC(fr[0],numNodes,s,mr);
      _ALLOC(fr[1],numNodes,s,mr);
      _ALLOC(d_n,1,s,mr);
      CUBQL_CUDA_CALL(MemsetAsync(parent,0xff,numNodes*sizeof(uint32_t),s));
      CUBQL_CUDA_CALL(MemsetAsync(arrived,0,numNodes*sizeof(uint32_t),s));
      tlParents<<<divRoundUp(numNodes,256),256,0,s>>>(bvh.nodes,numNodes,parent);
      tlCount<<<divRoundUp(numNodes,256),256,0,s>>>(bvh.nodes,numNodes,parent,arrived,N);
      const int zero = 0;
      CUBQL_CUDA_CALL(MemcpyAsync(newIDs,bvh.primIDs,bvh.numPrims*sizeof(uint32_t),
                                  cudaMemcpyDeviceToDevice,s));
      CUBQL_CUDA_CALL(MemsetAsync(start,0,sizeof(uint32_t),s));
      CUBQL_CUDA_CALL(MemcpyAsync(fr[0],&zero,sizeof(int),cudaMemcpyHostToDevice,s));
      int nIn = 1, cur = 0;
      while (nIn > 0) {
        CUBQL_CUDA_CALL(MemsetAsync(d_n,0,sizeof(int),s));
        tlAssign<<<divRoundUp(nIn,256),256,0,s>>>
          (bvh.nodes,N,start,fr[cur],nIn,fr[1-cur],d_n,bvh.primIDs,newIDs);
        CUBQL_CUDA_CALL(MemcpyAsync(&nIn,d_n,sizeof(int),cudaMemcpyDeviceToHost,s));
        CUBQL_CUDA_CALL(StreamSynchronize(s));
        cur = 1-cur;
      }
      CUBQL_CUDA_CALL(MemcpyAsync(bvh.primIDs,newIDs,bvh.numPrims*sizeof(uint32_t),
                                  cudaMemcpyDeviceToDevice,s));
      CUBQL_CUDA_CALL(StreamSynchronize(s));
      _FREE(N,s,mr); _FREE(start,s,mr); _FREE(newIDs,s,mr);
      _FREE(fr[0],s,mr); _FREE(fr[1],s,mr); _FREE(d_n,s,mr);
      _FREE(parent,s,mr); _FREE(arrived,s,mr); _FREE(d_changed,s,mr);
      return total;
    }

    /*! SAH cost of a binary BVH (cNode 1, cPrim 1, relative to the root
        box): sum[0] += inner areas, sum[1] += leaf area x prims */
    __global__ void binarySAH(const BinaryBVH<float,3>::Node *nodes, int numNodes,
                              double *sum)
    {
      const int n = threadIdx.x+blockIdx.x*blockDim.x;
      if (n >= numNodes || n == 1) return;
      const float a = w5aArea(nodes[n].bounds);
      if (nodes[n].admin.count) atomicAdd(&sum[1],(double)a*nodes[n].admin.count);
      else atomicAdd(&sum[0],(double)a);
    }
  } // ::cuBQL::w5aSAH
} // ::cuBQL
