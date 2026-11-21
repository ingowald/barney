// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0/

// #define FORCE_HOST_BUILDER 1
// #define CUBQL_CPU_BUILDER_IMPLEMENTATION 1

#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1

#include "rtcore/cudaCommon/Device.h"
#include "rtcore/cuda/Device.h"
#include "rtcore/cuda/Group.h"
#include "rtcore/cuda/Geom.h"

#define BARNEY_DEVICE_PROGRAM 1
#include "rtcore/cuda/TraceInterface.h"

#include "cuBQL/bvh.h"
#include "cuBQL/builder/cuda.h"
#include <cub/cub.cuh>
#include <cuda_fp16.h>
#if BARNEY_TRI_ASYNC_TMA
# include <cuda.h>
# include <cudaTypedefs.h>
#endif
#include <vector>

namespace BARNEY_NS {
  namespace rtc {
    
    Group::Group(Device *device)
      : device(device)
    {}
    
    Group::~Group()
    {
      SetActiveGPU forDuration(device);
      if (bvhNodes)
        BARNEY_CUDA_CALL_NOTHROW(Free(bvhNodes));
    }

    InstanceGroup::InstanceGroup(Device *device,
                                 const std::vector<Group *>  &groups,
                                 const std::vector<int>      &instanceIDs,
                                 const std::vector<affine3f> &xfms)
      : Group(device),
        groups(groups),
        instanceIDs(instanceIDs),
        xfms(xfms)
    {}

    InstanceGroup::~InstanceGroup()
    {
      SetActiveGPU forDuration(device);
      cuBQL::DeviceMemoryResource memResource;
      if (bvh.nodes)
        cuBQL::cuda::free(bvh,device->stream,memResource);
      if (d_instanceRecords)
        BARNEY_CUDA_CALL_NOTHROW(Free(d_instanceRecords));
      if (d_deviceRecord)
        BARNEY_CUDA_CALL_NOTHROW(Free(d_deviceRecord));
    }

    GeomGroup::GeomGroup(Device *device,
                         const std::vector<Geom *> &geoms)
      : Group(device),
        geoms(geoms)
    {}

    GeomGroup::~GeomGroup()
    {
      SetActiveGPU forDuration(device);
      if (sbt)
        BARNEY_CUDA_CALL_NOTHROW(Free(sbt));
      if (prims)
        BARNEY_CUDA_CALL_NOTHROW(Free(prims));
      // bvhNodes is freed by ~Group()
    }

    TrianglesGeomGroup::TrianglesGeomGroup(Device *device,
                                           const std::vector<Geom *> &geoms)
      : GeomGroup(device, geoms)
    {}

    __global__
    void writePrims(GeomGroup::Prim *prims,
                    int meshID,
                    int count)
    {
      int tid = threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= count) return;
      GeomGroup::Prim prim;
      prim.geomID = meshID;
      prim.primID = tid;
      prims[tid] = prim;
    }

    __global__
    void createTriangleBounds(box3f *primBounds,
                              const uint8_t *groupSBT,
                              size_t sbtEntrySize,
                              GeomGroup::Prim *prims,
                              int numPrims)
    {
      int tid = threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= numPrims) return;

      GeomGroup::Prim prim = prims[tid];
      int primID = prim.primID;
      const uint8_t *mySBT = groupSBT + prim.geomID * sbtEntrySize;
      const Geom::SBTHeader *header = (const Geom::SBTHeader *)mySBT;
      vec3i idx = header->triangles.indices[primID];
      vec3f v0 = header->triangles.vertices[idx.x];
      vec3f v1 = header->triangles.vertices[idx.y];
      vec3f v2 = header->triangles.vertices[idx.z];
      box3f bb = box3f().including(v0).including(v1).including(v2);

      primBounds[tid] = bb;
    }
    
    __global__
    void reorderPrims(GeomGroup::Prim *out,
                      GeomGroup::Prim *in,
                      const uint32_t *primIDs,
                      int numPrims)
    {
      int tid = threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= numPrims) return;
      out[tid] = in[primIDs[tid]];
    }

    __global__
    void computeInstanceBounds(box3f *instBounds,
                               InstanceGroup::InstanceRecord *instances,
                               int numInstances)
    {
      int tid = threadIdx.x+blockIdx.x*blockDim.x;
      if (tid >= numInstances) return;

      box3f bounds;
      InstanceGroup::InstanceRecord inst = instances[tid];
      bounds = (const box3f&)inst.group.bvhNodes[0].bounds;
      instBounds[tid] = xfmBounds(inst.objectToWorldXfm,bounds);
    }

    void InstanceGroup::setTransforms(const std::vector<affine3f> &newXfms)
    {
      xfms = newXfms;
    }

    void InstanceGroup::buildAccel()
    {
      SetActiveGPU forDuration(device);
      
      BARNEY_CUDA_SYNC_CHECK();
      
      // ------------------------------------------------------------------
      // create and upload instance records
      // ------------------------------------------------------------------
      int numInstances = groups.size();
      std::vector<InstanceRecord> h_instances(numInstances);
      allWide = numInstances > 0;
      bool anyTri = false, triNotWide = false;
      for (int instID=0;instID<numInstances;instID++) {
        auto &inst = h_instances[instID];
        inst.group = ((GeomGroup*)groups[instID])->getRecord();
        if (!inst.group.isTrianglesGroup || !inst.group.wide4) allWide = false;
        if (inst.group.isTrianglesGroup) {
          anyTri = true;
          if (!inst.group.wide4) triNotWide = true;
        }
        inst.worldToObjectXfm = rcp(xfms[instID]);
        inst.objectToWorldXfm = xfms[instID];
        inst.ID = instanceIDs.empty()?instID:instanceIDs[instID];
      }
      triWide = anyTri && !triNotWide;
      if (d_instanceRecords) {
        BARNEY_CUDA_CALL(Free(d_instanceRecords));
        d_instanceRecords = 0;
      }
      if (numInstances) {
        BARNEY_CUDA_CALL(Malloc((void **)&d_instanceRecords,
                                numInstances*sizeof(InstanceRecord)));
        BARNEY_CUDA_CALL(Memcpy(d_instanceRecords,h_instances.data(),
                                numInstances*sizeof(InstanceRecord),
                                cudaMemcpyDefault));
      }
      h_instances.clear();
      device->sync();
      
      // ------------------------------------------------------------------
      // compute bounds for bvh constuction
      // ------------------------------------------------------------------
      box3f *instBounds = 0;
      if (numInstances) {
        BARNEY_CUDA_CALL(Malloc((void **)&instBounds,
                                numInstances*sizeof(box3f)));
        computeInstanceBounds<<<divRoundUp(numInstances,1024),1024,0,device->stream>>>
          (instBounds,d_instanceRecords,numInstances);
      }
      device->sync();

      // ------------------------------------------------------------------
      // build the bvh
      // ------------------------------------------------------------------
      cuBQL::DeviceMemoryResource memResource;
      if (bvh.nodes) {
        cuBQL::cuda::free(bvh,device->stream,memResource);
        bvh.nodes = 0;
        bvh.primIDs = 0;
      }
      cuBQL::BuildConfig buildConfig;
      buildConfig.maxAllowedLeafSize = 1;
#if FORCE_HOST_BUILDER
      BARNEY_CUDA_SYNC_CHECK();
      int numPrims = numInstances;
      std::vector<cuBQL::box3f> h_boxes(numPrims);
      BARNEY_CUDA_CALL(Memcpy(h_boxes.data(),
                              instBounds,
                              numPrims*sizeof(*instBounds),
                              cudaMemcpyDefault));
      BARNEY_CUDA_SYNC_CHECK();
      cuBQL::cpuBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)h_boxes.data(),
                        numPrims,
                        buildConfig);
      typedef typename cuBQL::BinaryBVH<float,3>::node_t node3f;
      node3f *d_nodes;
      BARNEY_CUDA_CALL(Malloc((void **)&d_nodes,
                              bvh.numNodes*sizeof(*d_nodes)));
      BARNEY_CUDA_CALL(Memcpy(d_nodes,bvh.nodes,
                              bvh.numNodes*sizeof(*d_nodes),
                              cudaMemcpyDefault));
      BARNEY_CUDA_SYNC_CHECK();
      uint32_t *d_primIDs;
      BARNEY_CUDA_CALL(Malloc((void **)&d_primIDs,
                              numPrims*sizeof(*d_primIDs)));
      BARNEY_CUDA_CALL(Memcpy(d_primIDs,bvh.primIDs,
                              numPrims*sizeof(*d_primIDs),
                              cudaMemcpyDefault));
      BARNEY_CUDA_SYNC_CHECK();

      delete[] bvh.nodes; bvh.nodes = d_nodes;
      delete[] bvh.primIDs; bvh.primIDs = d_primIDs;
      
#else
      cuBQL::gpuBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)instBounds,
                        numInstances,
                        buildConfig,
                        device->stream,
                        memResource);
#endif
      device->sync();
      BARNEY_CUDA_CALL(Free(instBounds));
      
      // ------------------------------------------------------------------
      // allocate device descriptor
      // ------------------------------------------------------------------
      DeviceRecord dd;
      dd.bvh.nodes = bvh.nodes;
      dd.bvh.primIDs = bvh.primIDs;
      dd.instanceRecords = d_instanceRecords;

      if (!d_deviceRecord)
        BARNEY_CUDA_CALL(Malloc((void **)&d_deviceRecord,
                                sizeof(DeviceRecord)));
      BARNEY_CUDA_CALL(Memcpy(d_deviceRecord,&dd,
                              sizeof(DeviceRecord),
                              cudaMemcpyDefault));
      device->sync();
      d_accel = d_deviceRecord;
    }
    
    
    // ==================================================================
    // tensor-core cluster BLAS (see ClusterBLAS.h)
    // ==================================================================
    __global__ void k_markClusterLeaves(const cuBQL::bvh3f::Node *nodes,
                                        int numNodes, uint32_t *flags)
    {
      const int i = threadIdx.x+blockIdx.x*blockDim.x;
      if (i >= numNodes) return;
      flags[i] = nodes[i].admin.count > 0 ? 1u : 0u;
    }

    inline __device__ uint32_t packHalf2(float lo, float hi)
    {
      __half2 h = __floats2half2_rn(lo,hi);
      return *(uint32_t *)&h;
    }

    enum { CB_WARPS = 4 };

    /*! one warp per BVH node; leaves become clusters */
    __global__ void __launch_bounds__(32*CB_WARPS)
    k_buildClusters(cuBQL::bvh3f::Node *nodes,
                    int numNodes,
                    const uint32_t *bvhPrimIDs,
                    const uint32_t *clusterOfNode,
                    const GeomGroup::Prim *prims,
                    const uint8_t *sbt,
                    size_t sbtEntrySize,
                    ClusterHeader *headers,
                    uint32_t *frag,
                    float4 *triV,
                    int2 *slotPrim,
                    float epsScale)
    {
      __shared__ float cols[CB_WARPS][CLUSTER_SIZE][3][8];
      const int warp = threadIdx.x/32, lane = threadIdx.x&31;
      const int ni = blockIdx.x*CB_WARPS + warp;
      if (ni >= numNodes) return;
      const cuBQL::bvh3f::Node node = nodes[ni];
      if (node.admin.count == 0) return;
      const int cid   = clusterOfNode[ni];
      const int count = (int)node.admin.count;
      const int ofs   = (int)node.admin.offset;
      const vec3f lo = (const vec3f&)node.bounds.lower;
      const vec3f hi = (const vec3f&)node.bounds.upper;
      const vec3f center = 0.5f*(lo+hi);
      const vec3f he = 0.5f*(hi-lo);
      const float ext = max(max(he.x,he.y),max(he.z,1e-30f));
      const float scale = 1.f/ext;
      const int numGroups = (count+7)/8;
      float maxM = 0.f, maxD = 0.f;
      for (int s = lane; s < numGroups*8; s += 32) {
        const int slot = cid*CLUSTER_SIZE + s;
        if (s < count) {
          const GeomGroup::Prim prim = prims[bvhPrimIDs[ofs+s]];
          const Geom::SBTHeader *h
            = (const Geom::SBTHeader *)(sbt + prim.geomID*sbtEntrySize);
          const vec3i idx = h->triangles.indices[prim.primID];
          const vec3f w[3] = { h->triangles.vertices[idx.x],
                               h->triangles.vertices[idx.y],
                               h->triangles.vertices[idx.z] };
          for (int k=0;k<3;k++)
            triV[slot*3+k] = make_float4(w[k].x,w[k].y,w[k].z,0.f);
          slotPrim[slot] = make_int2(prim.geomID,prim.primID);
          vec3f l[3];
          for (int k=0;k<3;k++) l[k] = (w[k]-center)*scale;
          for (int e=0;e<3;e++) {
            const vec3f a = l[e], b = l[(e+1)%3];
            const vec3f D = b-a, M = cross(a,b);
            maxM = max(maxM,length(M));
            maxD = max(maxD,length(D));
            float *c = cols[warp][s][e];
            c[0]=M.x; c[1]=M.y; c[2]=M.z; c[3]=D.x; c[4]=D.y; c[5]=D.z;
            c[6]=0.f; c[7]=(e==0)?1.f:((e==1)?-1.f:0.f);
          }
        } else {
          // padding slot: bias makes it a guaranteed miss (sides 1,-1,0)
          for (int k=0;k<3;k++) triV[slot*3+k] = make_float4(0.f,0.f,0.f,0.f);
          slotPrim[slot] = make_int2(-1,-1);
          for (int e=0;e<3;e++) {
            const float bias = (e==0)?1.f:((e==1)?-1.f:0.f);
            float *c = cols[warp][s][e];
            for (int q=0;q<6;q++) c[q] = 0.f;
            c[6] = bias; c[7] = bias;
          }
        }
      }
      for (int o=16;o>0;o>>=1) {
        maxM = max(maxM,__shfl_xor_sync(0xffffffffu,maxM,o));
        maxD = max(maxD,__shfl_xor_sync(0xffffffffu,maxD,o));
      }
      __syncwarp();
      // B fragments (m16n8k8, col-major): lane (g,t) holds col[tri g][2t,2t+1]
      uint32_t *f = frag + (size_t)cid*CLUSTER_GROUPS*96;
      const int g = lane>>2, t = lane&3;
      for (int j=0;j<numGroups;j++)
        for (int e=0;e<3;e++) {
          const float *c = cols[warp][j*8+g][e];
          f[(j*3+e)*32+lane] = packHalf2(c[2*t],c[2*t+1]);
        }
      if (lane == 0) {
        ClusterHeader hdr;
        hdr.center    = center;
        hdr.scale     = scale;
        hdr.numTris   = count;
        hdr.slotOfs   = cid*CLUSTER_SIZE;
        // FP16 input rounding: |err| <~ 2*2^-11*(|d||M| + |m||D|) with
        // |d| = 1 and |m| <~ 2 for rays reaching the box; 4x safety
        hdr.eps = epsScale*(4.f*2.f*4.8828125e-4f*(maxM+2.f*maxD)+1e-6f);
        // FP32: o_local = (o-c)*s has error ~2R*2^-24 at distance R, and
        // the moment o_local x d inherits it: |ds| <~ 4R*2^-24*|D|; the
        // exact test's own decision band is of the same order; 16x
        // safety on the sum
        hdr.epsPerDist = epsScale*(16.f*8.f*5.9604645e-8f*maxD);
        headers[cid] = hdr;
        nodes[ni].admin.offset = cid;
      }
    }

    void TrianglesGeomGroup::freeClusterBLAS()
    {
      SetActiveGPU forDuration(device);
      if (clusters.nodes)    BARNEY_CUDA_CALL_NOTHROW(Free((void*)clusters.nodes));
      if (clusters.headers)  BARNEY_CUDA_CALL_NOTHROW(Free((void*)clusters.headers));
      if (clusters.frag)     BARNEY_CUDA_CALL_NOTHROW(Free((void*)clusters.frag));
      if (clusters.triV)     BARNEY_CUDA_CALL_NOTHROW(Free((void*)clusters.triV));
      if (clusters.slotPrim) BARNEY_CUDA_CALL_NOTHROW(Free((void*)clusters.slotPrim));
      clusters = {};
    }

    /*! one level of the binary -> 4-wide BVH collapse (GPU, BFS): wide
        node i of this level takes binary treelet rootsIn[i]'s children,
        repeatedly opening the inner child with the largest surface area
        until it has 4. Inner children get the next level's slots
        (nextBase + k), leaves keep their binary prim range. */
    __device__ inline float pow2f(int e) { return __int_as_float((e+127) << 23); }

    /*! quantize one wide node's children (outward, verified with the
        exact decode used in traversal) */
    __device__ inline void quantize(WideNode4Q &q, const WideNode4 &w,
                                    const cuBQL::box3f &U, int nc, int *err)
    {
      const float ulo[3] = { U.lower.x, U.lower.y, U.lower.z };
      const float uhi[3] = { U.upper.x, U.upper.y, U.upper.z };
      for (int a = 0; a < 3; a++) {
        q.origin[a] = ulo[a];
        const float ext = fmaxf(uhi[a]-ulo[a],1e-30f);
        int e; frexpf(ext/255.f,&e); // ext/255 < 2^e
        e = max(e,-126);
        while (true) {
          const float s = pow2f(e);
          bool ok = true;
          for (int k = 0; k < nc && ok; k++) {
            float lq = floorf((w.lo[a][k]-ulo[a])/s);
            float hq = ceilf ((w.hi[a][k]-ulo[a])/s);
            lq = fmaxf(lq,0.f);
            while (lq > 0.f && fmaf(lq,s,ulo[a]) > w.lo[a][k]) lq -= 1.f;
            while (fmaf(hq,s,ulo[a]) < w.hi[a][k]) hq += 1.f;
            if (fmaf(lq,s,ulo[a]) > w.lo[a][k] || hq > 255.f) { ok = false; break; }
            q.lo[a][k] = (uint8_t)lq; q.hi[a][k] = (uint8_t)hq;
          }
          if (ok) break;
          if (++e > 127) { *err = 1; break; }
        }
        q.exp[a] = (int8_t)max(-127,min(127,e));
        for (int k = nc; k < 4; k++) { q.lo[a][k] = 0; q.hi[a][k] = 0; }
      }
      q.pad0 = 0;
      for (int k = 0; k < 4; k++) q.ref[k] = w.ref[k];
      q.pad1[0] = q.pad1[1] = 0;
    }

    __global__ void k_collapseLevel(const cuBQL::bvh3f::Node *bin,
                                    WideNode *level,
                                    const int *rootsIn, int nIn,
                                    int *rootsOut, int *nOut,
                                    uint32_t nextBase, int *err)
    {
      const int i = threadIdx.x + blockIdx.x*blockDim.x;
      if (i >= nIn) return;
      auto area = [&](int n) {
        const auto &b = bin[n].bounds;
        const float dx = b.upper.x-b.lower.x, dy = b.upper.y-b.lower.y,
          dz = b.upper.z-b.lower.z;
        return dx*dy+dy*dz+dz*dx;
      };
      auto isLeaf = [&](int n) { return bin[n].admin.count != 0; };
      int ch[4], nc = 0;
      const int b = rootsIn[i];
      if (isLeaf(b)) ch[nc++] = b;
      else { ch[nc++] = (int)bin[b].admin.offset; ch[nc++] = (int)bin[b].admin.offset+1; }
      while (nc < 4) {
        int best = -1; float bestA = -1.f;
        for (int k = 0; k < nc; k++)
          if (!isLeaf(ch[k]) && area(ch[k]) > bestA) { bestA = area(ch[k]); best = k; }
        if (best < 0) break;
        const int open = ch[best];
        ch[best] = (int)bin[open].admin.offset;
        ch[nc++] = (int)bin[open].admin.offset+1;
      }
      WideNode4 node;
      for (int k = 0; k < 4; k++) {
        node.pad[k] = 0;
        if (k >= nc) {
#if BARNEY_WIDE_QUANT
          const float E = 0.f;
#else
          /* an all-+inf box misses every ray with a finite tmax: in a
             slab test each axis contributes +inf to tin (direction > 0)
             or -inf to tout (direction < 0), so the traversal needs no
             EMPTY compare (refs stay EMPTY for the generic walk) */
          const float E = __int_as_float(0x7f800000);
#endif
          node.lo[0][k] = node.lo[1][k] = node.lo[2][k] = E;
          node.hi[0][k] = node.hi[1][k] = node.hi[2][k] = E;
          node.ref[k] = WideNode4::EMPTY;
          continue;
        }
        const auto &n = bin[ch[k]];
        node.lo[0][k] = n.bounds.lower.x; node.hi[0][k] = n.bounds.upper.x;
        node.lo[1][k] = n.bounds.lower.y; node.hi[1][k] = n.bounds.upper.y;
        node.lo[2][k] = n.bounds.lower.z; node.hi[2][k] = n.bounds.upper.z;
        if (isLeaf(ch[k])) {
          if (n.admin.count > WideNode4::MAX_LEAF ||
              n.admin.offset >= (1ull << WideNode4::OFS_BITS)) *err = 1;
          node.ref[k] = WideNode4::LEAF
            | ((uint32_t)n.admin.count << WideNode4::OFS_BITS)
            | ((uint32_t)n.admin.offset & ((1u << WideNode4::OFS_BITS)-1));
        } else {
          const int slot = atomicAdd(nOut,1);
          rootsOut[slot] = ch[k];
          node.ref[k] = nextBase + (uint32_t)slot;
        }
      }
#if BARNEY_WIDE_QUANT
      cuBQL::box3f U = bin[b].bounds;
      WideNode4Q qn;
      quantize(qn,node,U,nc,err);
      level[i] = qn;
#else
      // bank-swizzled store (see wideSlot): this level starts at
      // global node index nextBase - nIn
      const uint32_t gi = nextBase - (uint32_t)nIn + (uint32_t)i;
      const float4 *src = (const float4 *)&node;
      float4 *dst = (float4 *)&level[i];
      for (int c = 0; c < 8; c++)
        dst[wideSlot16(c,gi)] = src[c];
#endif
    }

    /*! SAH-optimal collapse (dynamic program after Ylitie et al. 2017,
        "Efficient incoherent ray traversal on GPUs through compressed
        wide BVHs"). Per binary node, C[i-1] = cheapest cover of its
        subtree with at most i child slots of a wide node, where a slot
        is a wide node (cost cNode x area plus its own slots), a leaf of
        the subtree's prims if they are contiguous in BVH order and at
        most MAX_LEAF (cost (cLeaf + cPrim x prims) x area), or the
        subtree split further. Bottom-up on the GPU: a thread starts at
        each binary leaf and the second child to arrive at a parent
        computes it (as in a bounds refit). Versus the greedy collapse:
        about 30% fewer wide nodes and 5% less frame time on blobs; the
        DP adds about 1 ms per 4M-triangle BLAS. */
    struct WideCosts { float cNode, cLeaf, cPrim; };
    /*! triangle costs relative to a wide-node visit (measured m3 step
        costs; frame time is flat for cPrim 0.6..2.0) */
    static const WideCosts triangleWideCosts = { 1.f, 0.2f, 0.8f };
    /*! user geometry: every prim is a dispatched intersection program,
        so leaves are rarely merged (cPrim 1 is slower than the greedy
        collapse; 2..8 are 0.5-1% faster) */
    static const WideCosts userWideCosts = { 1.f, 0.2f, 4.f };

    struct alignas(16) WideDP {
      float    C[4];        // [i-1]: cost with at most i slots
      uint32_t N, lo, hi;   // prims, prim range [lo,hi) in BVH order
      uint8_t  k[3];        // [j-2]: left share when j slots are split
      uint8_t  flags;       // DP_*
    };
    static_assert(sizeof(WideDP) == 32, "WideDP layout");
    enum { DP_LEAF = 1,     // the single-slot cover is a leaf
           DP_CONTIG = 2,   // prims of the subtree are contiguous
           DP_SPLIT = 4 };  // << (i-2): C[i-1] splits into children

    __device__ inline float halfArea(const cuBQL::box3f &b)
    {
      const float dx = b.upper.x-b.lower.x, dy = b.upper.y-b.lower.y,
        dz = b.upper.z-b.lower.z;
      return dx*dy+dy*dz+dz*dx;
    }

    __global__ void k_wideParents(const cuBQL::bvh3f::Node *bin,
                                  uint32_t numNodes, uint32_t *parent)
    {
      const uint32_t i = threadIdx.x + blockIdx.x*blockDim.x;
      if (i >= numNodes || bin[i].admin.count != 0) return;
      const uint32_t c = (uint32_t)bin[i].admin.offset;
      parent[c] = i; parent[c+1] = i;
    }

    __device__ inline WideDP ldcgDP(const WideDP *p)
    {
      WideDP r;
      ((uint4 *)&r)[0] = __ldcg((const uint4 *)p);
      ((uint4 *)&r)[1] = __ldcg((const uint4 *)p + 1);
      return r;
    }

    __global__ void k_wideDP(const cuBQL::bvh3f::Node *bin, uint32_t numNodes,
                             const uint32_t *parent, uint32_t *arrived,
                             WideDP *dp, WideCosts cost, int *err)
    {
      uint32_t n = threadIdx.x + blockIdx.x*blockDim.x;
      if (n >= numNodes || bin[n].admin.count == 0) return;
      {
        const cuBQL::bvh3f::Node &b = bin[n];
        WideDP I;
        I.N = (uint32_t)b.admin.count;
        I.lo = (uint32_t)b.admin.offset; I.hi = I.lo + I.N;
        if (I.N > WideNode4::MAX_LEAF
            || b.admin.offset >= (1ull << WideNode4::OFS_BITS)) *err = 1;
        const float c = halfArea(b.bounds) * (cost.cLeaf + cost.cPrim*I.N);
        for (int i = 0; i < 4; i++) I.C[i] = c;
        I.k[0] = I.k[1] = I.k[2] = 0;
        I.flags = DP_LEAF | DP_CONTIG;
        dp[n] = I;
      }
      while (true) {
        const uint32_t p = parent[n];
        if (p == 0xffffffffu) return;
        __threadfence();
        if (atomicAdd(&arrived[p],1u) == 0) return; // the sibling finishes p
        __threadfence();
        const uint32_t c = (uint32_t)bin[p].admin.offset;
        const WideDP L = ldcgDP(dp+c), R = ldcgDP(dp+c+1);
        const float A = halfArea(bin[p].bounds);
        const float INF = __int_as_float(0x7f800000);
        WideDP I;
        I.N = L.N + R.N;
        I.lo = min(L.lo,R.lo); I.hi = max(L.hi,R.hi);
        const bool contig = (L.flags & R.flags & DP_CONTIG) && (I.hi - I.lo == I.N);
        float dist[5] = { INF, INF, INF, INF, INF };
        I.k[0] = I.k[1] = I.k[2] = 1;
        for (int j = 2; j <= 4; j++)
          for (int k = 1; k < j; k++) {
            const float v = L.C[k-1] + R.C[j-k-1];
            if (v < dist[j]) { dist[j] = v; I.k[j-2] = (uint8_t)k; }
          }
        const float cInner = A*cost.cNode + dist[4];
        const float cLeaf
          = (contig && I.N <= WideNode4::MAX_LEAF
             && I.lo < (1u << WideNode4::OFS_BITS))
          ? A*(cost.cLeaf + cost.cPrim*I.N) : INF;
        I.flags = (contig ? DP_CONTIG : 0) | (cLeaf <= cInner ? DP_LEAF : 0);
        I.C[0] = fminf(cLeaf,cInner);
        for (int i = 2; i <= 4; i++) {
          const bool split = dist[i] < I.C[0];
          if (split) I.flags |= DP_SPLIT << (i-2);
          I.C[i-1] = split ? dist[i] : I.C[0];
        }
        dp[p] = I;
        n = p;
      }
    }

    /*! one level of wide nodes from the DP decisions (as k_collapseLevel) */
    __global__ void k_wideEmitLevel(const cuBQL::bvh3f::Node *bin,
                                    const WideDP *dp, WideNode *level,
                                    const int *rootsIn, int nIn,
                                    int *rootsOut, int *nOut,
                                    uint32_t nextBase, bool rootLevel)
    {
      const int i = threadIdx.x + blockIdx.x*blockDim.x;
      if (i >= nIn) return;
      auto isLeaf = [&](int n) { return bin[n].admin.count != 0; };
      const int b = rootsIn[i];
      int slots[4], ns = 0;
      if (isLeaf(b) || (rootLevel && (dp[b].flags & DP_LEAF))) {
        slots[ns++] = b;
      } else {
        // b is a wide node: split its 4 slots down the DP decisions
        struct E { int m, i; bool force; } st[8];
        int sp = 0;
        st[sp++] = { b, 4, true };
        while (sp > 0 && ns < 4) {
          const E e = st[--sp];
          const uint8_t f = dp[e.m].flags;
          if (!isLeaf(e.m) && e.i >= 2
              && (e.force || (f & (DP_SPLIT << (e.i-2))))) {
            const int k = dp[e.m].k[e.i-2];
            const int c = (int)bin[e.m].admin.offset;
            st[sp++] = { c+1, e.i-k, false };
            st[sp++] = { c,   k,     false };
          } else
            slots[ns++] = e.m;
        }
      }
      WideNode4 node;
      for (int k = 0; k < 4; k++) {
        node.pad[k] = 0;
        if (k >= ns) {
          const float E = __int_as_float(0x7f800000); // always a miss
          node.lo[0][k] = node.lo[1][k] = node.lo[2][k] = E;
          node.hi[0][k] = node.hi[1][k] = node.hi[2][k] = E;
          node.ref[k] = WideNode4::EMPTY;
          continue;
        }
        const int s = slots[k];
        const auto &bb = bin[s].bounds;
        node.lo[0][k] = bb.lower.x; node.hi[0][k] = bb.upper.x;
        node.lo[1][k] = bb.lower.y; node.hi[1][k] = bb.upper.y;
        node.lo[2][k] = bb.lower.z; node.hi[2][k] = bb.upper.z;
        if (isLeaf(s) || (dp[s].flags & DP_LEAF)) {
          node.ref[k] = WideNode4::LEAF
            | (dp[s].N << WideNode4::OFS_BITS) | dp[s].lo;
        } else {
          const int slot = atomicAdd(nOut,1);
          rootsOut[slot] = s;
          node.ref[k] = nextBase + (uint32_t)slot;
        }
      }
      const uint32_t gi = nextBase - (uint32_t)nIn + (uint32_t)i;
      const float4 *src = (const float4 *)&node;
      float4 *dst = (float4 *)&level[i];
      for (int c = 0; c < 8; c++)
        dst[wideSlot16(c,gi)] = src[c];
    }

    /*! collapse the (device) binary BLAS into a 4-wide BVH on the GPU,
        level by level; null if a leaf does not fit the ref encoding */
    std::vector<TreeletSub> &treeletSubs() { static std::vector<TreeletSub> v; return v; }
    bool &treeletSubsDirty() { static bool d = false; return d; }

#if BARNEY_TRI_TREELET
# ifndef BARNEY_TRI_TREELET_T
#  define BARNEY_TRI_TREELET_T 256
# endif
    /*! treelet layout of a wide BVH (in place): the top region (nodes whose
        subtree has more than T nodes, original order) first, then every
        bottom subtree (maximal subtree of at most T nodes) as one
        contiguous block (BFS order inside); child refs rewritten, the
        bank swizzle recomputed for the new indices. Registers the
        subtrees globally and returns the root -> subtree id table */
    static void treeletRelayout(Device *device, void *wide, uint32_t numWide,
                                uint32_t *&dSubOf, uint32_t &topCount)
    {
      const uint32_t T = BARNEY_TRI_TREELET_T;
      std::vector<WideNode4> h(numWide);
      BARNEY_CUDA_CALL(Memcpy(h.data(),wide,(size_t)numWide*sizeof(WideNode4),
                              cudaMemcpyDefault));
      auto chunk = [&](std::vector<WideNode4> &v, uint32_t i, uint32_t c) -> uint4 &
      { return ((uint4 *)&v[i])[wideSlot16(c,i)]; };
      auto inner = [](uint32_t r)
      { return !(r & WideNode4::LEAF) && r != WideNode4::EMPTY; };
      std::vector<uint32_t> parent(numWide,~0u), size(numWide,1);
      for (uint32_t i = 0; i < numWide; i++) {
        const uint4 r = chunk(h,i,6);
        for (uint32_t c : {r.x,r.y,r.z,r.w})
          if (inner(c)) {
            if (c <= i || c >= numWide) {
              fprintf(stderr,"#barney: treelet relayout: unexpected child order\n");
              dSubOf = 0; topCount = 0; return;
            }
            parent[c] = i;
          }
      }
      for (uint32_t i = numWide; i-- > 0; )
        if (parent[i] != ~0u) size[parent[i]] += size[i];
      std::vector<uint32_t> order; order.reserve(numWide);
      for (uint32_t i = 0; i < numWide; i++) if (size[i] > T) order.push_back(i);
      topCount = (uint32_t)order.size();
      std::vector<uint32_t> roots;
      for (uint32_t i = 0; i < numWide; i++)
        if (size[i] <= T && (parent[i] == ~0u || size[parent[i]] > T)) roots.push_back(i);
      auto &subs = treeletSubs();
      const uint32_t sidBase = (uint32_t)subs.size();
      std::vector<uint32_t> rootPos(roots.size());
      for (size_t k = 0; k < roots.size(); k++) {
        rootPos[k] = (uint32_t)order.size();
        size_t head = order.size();
        order.push_back(roots[k]);
        while (head < order.size()) {
          const uint4 r = chunk(h,order[head++],6);
          for (uint32_t c : {r.x,r.y,r.z,r.w}) if (inner(c)) order.push_back(c);
        }
        subs.push_back({wide,rootPos[k],(uint32_t)(order.size()-rootPos[k])});
      }
      if (order.size() != numWide) {
        fprintf(stderr,"#barney: treelet relayout: %zu of %u nodes placed\n",order.size(),numWide);
        subs.resize(sidBase); dSubOf = 0; topCount = 0; return;
      }
      std::vector<uint32_t> newIdx(numWide);
      for (uint32_t p = 0; p < numWide; p++) newIdx[order[p]] = p;
      std::vector<WideNode4> out(numWide);
      for (uint32_t p = 0; p < numWide; p++) {
        const uint32_t o = order[p];
        for (uint32_t c = 0; c < 8; c++) {
          uint4 v = chunk(h,o,c);
          if (c == 6) {
            uint32_t *r = &v.x;
            for (int k = 0; k < 4; k++) if (inner(r[k])) r[k] = newIdx[r[k]];
          }
          chunk(out,p,c) = v;
        }
      }
      BARNEY_CUDA_CALL(Memcpy(wide,out.data(),(size_t)numWide*sizeof(WideNode4),
                              cudaMemcpyDefault));
      std::vector<uint32_t> subOf(numWide,~0u);
      for (size_t k = 0; k < roots.size(); k++) subOf[rootPos[k]] = sidBase + (uint32_t)k;
      BARNEY_CUDA_CALL(Malloc((void**)&dSubOf,numWide*sizeof(uint32_t)));
      BARNEY_CUDA_CALL(Memcpy(dSubOf,subOf.data(),numWide*sizeof(uint32_t),
                              cudaMemcpyDefault));
      treeletSubsDirty() = true;
      printf("#barney: treelet layout: %u wide nodes, %u top, %zu subtrees (T=%u)\n",
             numWide,topCount,roots.size(),T);
    }
#endif

#if BARNEY_TRI_ASYNC_TMA
    /*! TMA tensor map over a wide BVH: [numWide rows x 32 uint32] (one
        128-byte node per row), box 32 x 1 for tile::gather4, 128B swizzle;
        returned in device memory (the kernels read it from the group
        record) */
    static void *makeWideTensorMap(void *wide, uint32_t numWide)
    {
      static PFN_cuTensorMapEncodeTiled_v12000 encode = 0;
      if (!encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&encode,
                                cudaEnableDefault,&q);
        if (!encode) return 0;
      }
      CUtensorMap tm;
      cuuint64_t gdim[2] = {32, numWide};
      cuuint64_t gstr[1] = {128};
      cuuint32_t box[2]  = {32, 1};
      cuuint32_t es[2]   = {1, 1};
      if (encode(&tm,CU_TENSOR_MAP_DATA_TYPE_UINT32,2,wide,gdim,gstr,box,es,
                 CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
                 CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        fprintf(stderr,"#barney: cuTensorMapEncodeTiled failed\n");
        return 0;
      }
      void *d = 0;
      BARNEY_CUDA_CALL(Malloc(&d,sizeof(tm)));
      BARNEY_CUDA_CALL(Memcpy(d,&tm,sizeof(tm),cudaMemcpyHostToDevice));
      return d;
    }
#endif
    void *collapseToWide4(Device *device, const cuBQL::bvh3f::Node *bin,
                          uint32_t numNodes, const WideCosts *sah = 0,
                          uint32_t *numWide = 0)
    {
#if BARNEY_WIDE_QUANT
      sah = 0; // the DP emitter writes plain WideNode4s
#endif
      WideDP *dp = 0;
      if (sah) {
        uint32_t *parent = 0, *arrived = 0;
        int *d_err = 0;
        BARNEY_CUDA_CALL(Malloc((void**)&dp,numNodes*sizeof(WideDP)));
        BARNEY_CUDA_CALL(Malloc((void**)&parent,numNodes*sizeof(uint32_t)));
        BARNEY_CUDA_CALL(Malloc((void**)&arrived,numNodes*sizeof(uint32_t)));
        BARNEY_CUDA_CALL(Malloc((void**)&d_err,sizeof(int)));
        BARNEY_CUDA_CALL(Memset(parent,0xff,numNodes*sizeof(uint32_t)));
        BARNEY_CUDA_CALL(Memset(arrived,0,numNodes*sizeof(uint32_t)));
        BARNEY_CUDA_CALL(Memset(d_err,0,sizeof(int)));
        k_wideParents<<<divRoundUp((int)numNodes,128),128,0,device->stream>>>
          (bin,numNodes,parent);
        k_wideDP<<<divRoundUp((int)numNodes,128),128,0,device->stream>>>
          (bin,numNodes,parent,arrived,dp,*sah,d_err);
        int err = 0;
        BARNEY_CUDA_CALL(MemcpyAsync(&err,d_err,sizeof(int),
                                     cudaMemcpyDefault,device->stream));
        device->sync();
        BARNEY_CUDA_CALL(Free(parent));
        BARNEY_CUDA_CALL(Free(arrived));
        BARNEY_CUDA_CALL(Free(d_err));
        if (err) { BARNEY_CUDA_CALL(Free(dp)); return 0; }
      }
      int *roots[2] = { 0, 0 };
      int *d_nOut = 0, *d_err = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&roots[0],numNodes*sizeof(int)));
      BARNEY_CUDA_CALL(Malloc((void**)&roots[1],numNodes*sizeof(int)));
      BARNEY_CUDA_CALL(Malloc((void**)&d_nOut,sizeof(int)));
      BARNEY_CUDA_CALL(Malloc((void**)&d_err,sizeof(int)));
      BARNEY_CUDA_CALL(Memset(d_err,0,sizeof(int)));
      const int zero = 0;
      BARNEY_CUDA_CALL(Memcpy(roots[0],&zero,sizeof(int),cudaMemcpyDefault));
      std::vector<std::pair<WideNode*,int>> levels;
      int n = 1, cur = 0;
      uint32_t base = 0;
      bool ok = true;
      while (n > 0) {
        if ((uint64_t)base + n >= WideNode4::EMPTY) { ok = false; break; }
        WideNode *lvl = 0;
        BARNEY_CUDA_CALL(Malloc((void**)&lvl,n*sizeof(WideNode)));
        BARNEY_CUDA_CALL(Memset(d_nOut,0,sizeof(int)));
        if (dp)
          k_wideEmitLevel<<<divRoundUp(n,128),128,0,device->stream>>>
            (bin,dp,lvl,roots[cur],n,roots[1-cur],d_nOut,base+n,base == 0);
        else
          k_collapseLevel<<<divRoundUp(n,128),128,0,device->stream>>>
            (bin,lvl,roots[cur],n,roots[1-cur],d_nOut,base+n,d_err);
        int nNext = 0;
        BARNEY_CUDA_CALL(MemcpyAsync(&nNext,d_nOut,sizeof(int),
                                     cudaMemcpyDefault,device->stream));
        device->sync();
        levels.push_back({lvl,n});
        base += n;
        n = nNext;
        cur = 1-cur;
      }
      int err = 0;
      BARNEY_CUDA_CALL(Memcpy(&err,d_err,sizeof(int),cudaMemcpyDefault));
      void *wide = 0;
      if (ok && !err) {
        if (numWide) *numWide = (uint32_t)base;
        BARNEY_CUDA_CALL(Malloc(&wide,(size_t)base*sizeof(WideNode)));
        size_t ofs = 0;
        for (auto &l : levels) {
          BARNEY_CUDA_CALL(MemcpyAsync((WideNode*)wide+ofs,l.first,
                                       l.second*sizeof(WideNode),
                                       cudaMemcpyDefault,device->stream));
          ofs += l.second;
        }
        device->sync();
        // treelet model (tcrt/sol/treelet): BN_WIDE_DUMP=prefix writes the
        // wide tree as prefix_<(address >> 7) & 0x0fffffff>.bin (raw nodes)
        if (const char *wd = getenv("BN_WIDE_DUMP")) {
          std::vector<WideNode> h(base);
          BARNEY_CUDA_CALL(Memcpy(h.data(),wide,(size_t)base*sizeof(WideNode),
                                  cudaMemcpyDefault));
          char fn[1024];
          snprintf(fn,sizeof(fn),"%s_%07x.bin",wd,
                   (unsigned)(((uintptr_t)wide >> 7) & 0x0fffffffu));
          if (FILE *f = fopen(fn,"wb")) {
            fwrite(h.data(),sizeof(WideNode),base,f); fclose(f);
          }
        }
      }
      if (dp) BARNEY_CUDA_CALL(Free(dp));
      for (auto &l : levels) BARNEY_CUDA_CALL(Free(l.first));
      BARNEY_CUDA_CALL(Free(roots[0]));
      BARNEY_CUDA_CALL(Free(roots[1]));
      BARNEY_CUDA_CALL(Free(d_nOut));
      BARNEY_CUDA_CALL(Free(d_err));
      return wide;
    }

    TrianglesGeomGroup::~TrianglesGeomGroup()
    {
      freeClusterBLAS();
      if (wide4) {
        SetActiveGPU forDuration(device);
        BARNEY_CUDA_CALL_NOTHROW(Free(wide4));
      }
      if (wide4Tmap) {
        SetActiveGPU forDuration(device);
        BARNEY_CUDA_CALL_NOTHROW(Free(wide4Tmap));
      }
      if (triV) {
        SetActiveGPU forDuration(device);
        BARNEY_CUDA_CALL_NOTHROW(Free(triV));
      }
    }

    __global__ void k_gatherTriangles(float4 *triV,
                                      const GeomGroup::Prim *prims,
                                      int numPrims,
                                      const uint8_t *sbt,
                                      size_t sbtEntrySize)
    {
      const int i = threadIdx.x+blockIdx.x*blockDim.x;
      if (i >= numPrims) return;
      const GeomGroup::Prim prim = prims[i];
      const Geom::SBTHeader *h
        = (const Geom::SBTHeader *)(sbt + prim.geomID*sbtEntrySize);
      const vec3i idx = h->triangles.indices[prim.primID];
      const vec3f v0 = h->triangles.vertices[idx.x];
      const vec3f v1 = h->triangles.vertices[idx.y];
      const vec3f v2 = h->triangles.vertices[idx.z];
      // (v0, e1 = v1-v0, e2 = v2-v0): what the leaf test needs
      const vec3f e1 = v1 - v0, e2 = v2 - v0;
      triV[3*i+0] = make_float4(v0.x,v0.y,v0.z,0.f);
      triV[3*i+1] = make_float4(e1.x,e1.y,e1.z,0.f);
      triV[3*i+2] = make_float4(e2.x,e2.y,e2.z,0.f);
    }

    void TrianglesGeomGroup::buildClusterBLAS(const box3f *primBounds)
    {
      freeClusterBLAS();
      if (numPrims == 0) return;
      // SAH binary BVH with leaves of up to CLUSTER_SIZE triangles
      cuBQL::bvh3f cbvh;
      cuBQL::BuildConfig cfg;
      cfg.maxAllowedLeafSize = CLUSTER_SIZE;
      cfg.makeLeafThreshold  = CLUSTER_SIZE;
      cuBQL::DeviceMemoryResource memResource;
      cuBQL::cuda::sahBuilder(cbvh,
                              (const cuBQL::box_t<float,3>*)primBounds,
                              numPrims,cfg,device->stream,memResource);
      device->sync();
      const int numNodes = (int)cbvh.numNodes;

      // leaves -> cluster indices
      uint32_t *flags = 0, *clusterOfNode = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&flags,numNodes*sizeof(uint32_t)));
      BARNEY_CUDA_CALL(Malloc((void**)&clusterOfNode,numNodes*sizeof(uint32_t)));
      k_markClusterLeaves<<<divRoundUp(numNodes,256),256,0,device->stream>>>
        (cbvh.nodes,numNodes,flags);
      void *tmp = 0; size_t tmpBytes = 0;
      cub::DeviceScan::ExclusiveSum(tmp,tmpBytes,flags,clusterOfNode,numNodes,device->stream);
      BARNEY_CUDA_CALL(Malloc(&tmp,tmpBytes));
      cub::DeviceScan::ExclusiveSum(tmp,tmpBytes,flags,clusterOfNode,numNodes,device->stream);
      uint32_t lastFlag = 0, lastIdx = 0;
      BARNEY_CUDA_CALL(Memcpy(&lastFlag,flags+numNodes-1,sizeof(uint32_t),cudaMemcpyDefault));
      BARNEY_CUDA_CALL(Memcpy(&lastIdx,clusterOfNode+numNodes-1,sizeof(uint32_t),cudaMemcpyDefault));
      const int numClusters = (int)(lastIdx+lastFlag);

      // our own copy of the nodes (leaf offsets get remapped)
      cuBQL::bvh3f::Node *nodes = 0;
      ClusterHeader *headers = 0;
      uint32_t *frag = 0;
      float4 *triV = 0;
      int2 *slotPrim = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&nodes,numNodes*sizeof(*nodes)));
      BARNEY_CUDA_CALL(Memcpy(nodes,cbvh.nodes,numNodes*sizeof(*nodes),cudaMemcpyDefault));
      BARNEY_CUDA_CALL(Malloc((void**)&headers,numClusters*sizeof(*headers)));
      BARNEY_CUDA_CALL(Malloc((void**)&frag,
                              (size_t)numClusters*CLUSTER_GROUPS*96*sizeof(*frag)));
      BARNEY_CUDA_CALL(Malloc((void**)&triV,
                              (size_t)numClusters*CLUSTER_SIZE*3*sizeof(*triV)));
      BARNEY_CUDA_CALL(Malloc((void**)&slotPrim,
                              (size_t)numClusters*CLUSTER_SIZE*sizeof(*slotPrim)));
      k_buildClusters
        <<<divRoundUp(numNodes,(int)CB_WARPS),32*CB_WARPS,0,device->stream>>>
        (nodes,numNodes,cbvh.primIDs,clusterOfNode,prims,sbt,sbtEntrySize,
         headers,frag,triV,slotPrim,
         // debug knob for precision studies (margin multiplier)
         getenv("BARNEY_TC_EPS_SCALE") ? (float)atof(getenv("BARNEY_TC_EPS_SCALE")) : 1.f);
      device->sync();
      BARNEY_CUDA_CALL(Free(flags));
      BARNEY_CUDA_CALL(Free(clusterOfNode));
      BARNEY_CUDA_CALL(Free(tmp));
      cuBQL::cuda::free(cbvh,device->stream,memResource);
      device->sync();

      clusters.nodes       = nodes;
      clusters.headers     = headers;
      clusters.frag        = frag;
      clusters.triV        = triV;
      clusters.slotPrim    = slotPrim;
      clusters.numClusters = numClusters;
    }

    void TrianglesGeomGroup::buildAccel() 
    {
      BARNEY_CUDA_SYNC_CHECK();
      SetActiveGPU forDuration(device);

      // ------------------------------------------------------------------
      // compute SBT entry size
      // ------------------------------------------------------------------
      sbtEntrySize = 0;
      size_t align = sizeof(float4);
      for (int i=0;i<geoms.size();i++) {
        TrianglesGeom *geom = (TrianglesGeom *)geoms[i];
        sbtEntrySize = std::max(sbtEntrySize,geom->gt->sizeOfDD);
        sbtEntrySize = align*divRoundUp(sbtEntrySize,align);
      }
      sbtEntrySize += sizeof(Geom::SBTHeader);

      // ------------------------------------------------------------------
      // write SBT, and upload
      // ------------------------------------------------------------------
      std::vector<uint8_t> hostSBT(geoms.size()*sbtEntrySize);
      uint8_t *sbtPointer = hostSBT.data();
      for (int i=0;i<geoms.size();i++) {
        TrianglesGeom *geom = (TrianglesGeom *)geoms[i];
        Geom::SBTHeader *header
          = (Geom::SBTHeader *)sbtPointer;
        header->ah = ((TrianglesGeomType*)geom->gt)->ah;
        header->ch = ((TrianglesGeomType*)geom->gt)->ch;
        header->resolve = ((TrianglesGeomType*)geom->gt)->resolve;
        header->kind = 0;
        header->triangles.vertices = (const vec3f*)geom->vertices->getDD();
        header->triangles.indices  = (const vec3i*)geom->indices->getDD();
        assert(header->triangles.vertices);
        assert(header->triangles.indices);
        memcpy(sbtPointer+sizeof(Geom::SBTHeader),
               geom->data.data(),geom->data.size());
        sbtPointer += sbtEntrySize;
      }
      if (sbt) BARNEY_CUDA_CALL(Free(sbt));
      BARNEY_CUDA_CALL(Malloc((void**)&sbt,hostSBT.size()));
      BARNEY_CUDA_CALL(Memcpy(sbt,hostSBT.data(),hostSBT.size(),cudaMemcpyDefault));
      
      // ------------------------------------------------------------------
      // count prims and alloc geom/prim descriptors
      // ------------------------------------------------------------------
      numPrims = 0;
      for (int i=0;i<geoms.size();i++) {
        TrianglesGeom *geom = (TrianglesGeom *)geoms[i];
        assert(geom->numIndices);
        numPrims += geom->numIndices;
      }
      if (prims) BARNEY_CUDA_CALL(Free(prims));
      BARNEY_CUDA_CALL(Malloc((void**)&prims,numPrims*sizeof(Prim)));

      BARNEY_CUDA_SYNC_CHECK();
      // ------------------------------------------------------------------
      // write geom/prim descriptors
      // ------------------------------------------------------------------
      size_t ofs = 0;
      for (int i=0;i<geoms.size();i++) {
        TrianglesGeom *geom = (TrianglesGeom *)geoms[i];
        int count = geom->numIndices;
        writePrims<<<divRoundUp(count,1024),1024,0,device->stream>>>
          (prims+ofs,i,count);
        ofs += count;
      }

      BARNEY_CUDA_SYNC_CHECK();
      device->sync();

      // ------------------------------------------------------------------
      // alloc and write triangle bboxes 
      // ------------------------------------------------------------------
      box3f *primBounds = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&primBounds,numPrims*sizeof(box3f)));
      
      BARNEY_CUDA_SYNC_CHECK();
      createTriangleBounds
        <<<divRoundUp(numPrims,128),128,0,device->stream>>>
        (primBounds,sbt,sbtEntrySize,prims,numPrims);
      
      BARNEY_CUDA_SYNC_CHECK();
      device->sync();
      BARNEY_CUDA_SYNC_CHECK();
      
      // ------------------------------------------------------------------
      // build the bvh
      // ------------------------------------------------------------------
      if (this->bvhNodes) {
        BARNEY_CUDA_CALL(Free(this->bvhNodes));
        this->bvhNodes = 0;
      }
      cuBQL::bvh3f bvh;
      cuBQL::BuildConfig buildConfig;
#if FORCE_HOST_BUILDER
      BARNEY_CUDA_SYNC_CHECK();
      std::vector<cuBQL::box3f> h_boxes(numPrims);
      BARNEY_CUDA_CALL(Memcpy(h_boxes.data(),
                              primBounds,
                              numPrims*sizeof(*primBounds),
                              cudaMemcpyDefault));
      BARNEY_CUDA_SYNC_CHECK();
      cuBQL::cpuBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)h_boxes.data(),
                        numPrims,
                        buildConfig);
      typedef typename cuBQL::BinaryBVH<float,3>::node_t node3f;
      node3f *d_nodes;
      BARNEY_CUDA_CALL(Malloc((void **)&d_nodes,
                              bvh.numNodes*sizeof(*d_nodes)));
      BARNEY_CUDA_CALL(Memcpy(d_nodes,bvh.nodes,
                              bvh.numNodes*sizeof(*d_nodes),
                              cudaMemcpyDefault));
      uint32_t *d_primIDs;
      BARNEY_CUDA_CALL(Malloc((void **)&d_primIDs,
                              numPrims*sizeof(*d_primIDs)));
      BARNEY_CUDA_CALL(Memcpy(d_primIDs,bvh.primIDs,
                              numPrims*sizeof(*d_primIDs),
                              cudaMemcpyDefault));
      BARNEY_CUDA_SYNC_CHECK();
      delete[] bvh.nodes; bvh.nodes = d_nodes;
      delete[] bvh.primIDs; bvh.primIDs = d_primIDs;
#else
      // leaves of up to 2 triangles: measured best for the 4-wide
      // kernels on GB200 (1: deeper tree; 8/16: leaf tests dominate)
      buildConfig.maxAllowedLeafSize = 2;
      buildConfig.makeLeafThreshold  = 2;
      cuBQL::DeviceMemoryResource memResource;

      BARNEY_CUDA_SYNC_CHECK();

      if (device->triangleSAH)
        cuBQL::cuda::sahBuilder(bvh,
                                (const cuBQL::box_t<float,3>*)primBounds,
                                numPrims,
                                buildConfig,
                                device->stream,
                                memResource);
      else
        cuBQL::gpuBuilder(bvh,
                          (const cuBQL::box_t<float,3>*)primBounds,
                          numPrims,
                          buildConfig,
                          device->stream,
                          memResource);
      device->sync();
#endif
      // tensor-core cluster BLAS: needs the per-prim bounds and the prims
      // in their original order, so build it before both go away
      if (device->buildClusterBLAS)
        buildClusterBLAS(primBounds);
      else
        freeClusterBLAS();
      BARNEY_CUDA_CALL(Free(primBounds));
      
      // ------------------------------------------------------------------
      // reorder prims, store bvh, and release what we no longer need
      // ------------------------------------------------------------------
      this->bvhNodes = bvh.nodes;
      GeomGroup::Prim *reorderedPrims = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&reorderedPrims,numPrims*sizeof(GeomGroup::Prim)));
      reorderPrims
        <<<divRoundUp(numPrims,128),128,0,device->stream>>>
        (reorderedPrims,prims,bvh.primIDs,numPrims);
      
      device->sync();
      BARNEY_CUDA_CALL(Free(prims));
      this->prims = reorderedPrims;

      BARNEY_CUDA_CALL(Free(bvh.primIDs));
      bvh.primIDs = 0;

      // contiguous vertices in BVH prim order for the leaf tests
      if (triV) { BARNEY_CUDA_CALL(Free(triV)); triV = 0; }
      if (device->buildTriangleSoup && numPrims > 0) {
        BARNEY_CUDA_CALL(Malloc((void**)&triV,(size_t)numPrims*3*sizeof(float4)));
        k_gatherTriangles<<<divRoundUp(numPrims,128),128,0,device->stream>>>
          (triV,prims,numPrims,sbt,sbtEntrySize);
        device->sync();
      }

      // 4-wide BVH over the same leaves (GPU collapse of the binary BLAS)
      if (wide4) { BARNEY_CUDA_CALL(Free(wide4)); wide4 = 0; }
      if (wide4Tmap) { BARNEY_CUDA_CALL(Free(wide4Tmap)); wide4Tmap = 0; }
      uint32_t numWide = 0;
      if (device->buildWideBVH && triV && bvh.numNodes > 0)
        wide4 = collapseToWide4(device,bvh.nodes,bvh.numNodes,
                                device->wideSAH ? &triangleWideCosts : 0,
                                &numWide);
#if BARNEY_TRI_TREELET
      if (tlSubOf) { BARNEY_CUDA_CALL(Free(tlSubOf)); tlSubOf = 0; }
      tlTopCount = 0;
      if (wide4 && numWide) treeletRelayout(device,wide4,numWide,tlSubOf,tlTopCount);
#endif
#if BARNEY_TRI_ASYNC_TMA
      if (wide4 && numWide) wide4Tmap = makeWideTensorMap(wide4,numWide);
#endif
    }
    



    void UserGeomGroup::buildAccel() 
    {
      SetActiveGPU forDuration(device);

      // ------------------------------------------------------------------
      // compute SBT entry size
      // ------------------------------------------------------------------
      sbtEntrySize = 0;
      size_t align = sizeof(float4);
      for (int i=0;i<geoms.size();i++) {
        UserGeom *geom = (UserGeom *)geoms[i];
        sbtEntrySize = std::max(sbtEntrySize,geom->gt->sizeOfDD);
        sbtEntrySize = align*divRoundUp(sbtEntrySize,align);
      }
      sbtEntrySize += sizeof(Geom::SBTHeader);

      // ------------------------------------------------------------------
      // write SBT, and upload
      // ------------------------------------------------------------------
      std::vector<uint8_t> hostSBT(geoms.size()*sbtEntrySize);
      uint8_t *sbtPointer = hostSBT.data();
      for (int i=0;i<geoms.size();i++) {
        UserGeom *geom = (UserGeom *)geoms[i];
        Geom::SBTHeader *header
          = (Geom::SBTHeader *)sbtPointer;
        header->ah = ((UserGeomType*)geom->gt)->ah;
        header->ch = ((UserGeomType*)geom->gt)->ch;
        header->user.intersect = ((UserGeomType*)geom->gt)->intersect;
        header->resolve = ((UserGeomType*)geom->gt)->resolve;
        header->kind = ((UserGeomType*)geom->gt)->kind;
        // header->user.bounds = ((UserGeomType*)geom->gt)->bounds;
        memcpy(sbtPointer+sizeof(Geom::SBTHeader),
               geom->data.data(),geom->data.size());
        sbtPointer += sbtEntrySize;
      }
      if (sbt) BARNEY_CUDA_CALL(Free(sbt));
      BARNEY_CUDA_CALL(Malloc((void**)&sbt,hostSBT.size()));
      BARNEY_CUDA_CALL(Memcpy(sbt,hostSBT.data(),hostSBT.size(),cudaMemcpyDefault));
      
      // ------------------------------------------------------------------
      // count prims and alloc geom/prim descriptors
      // ------------------------------------------------------------------
      numPrims = 0;
      for (int i=0;i<geoms.size();i++) {
        UserGeom *geom = (UserGeom *)geoms[i];
        numPrims += geom->primCount;
      }
      
      if (prims) BARNEY_CUDA_CALL(Free(prims));
      BARNEY_CUDA_CALL(Malloc((void**)&prims,numPrims*sizeof(Prim)));

      // ------------------------------------------------------------------
      // write geom/prim descriptors and bounding boxes
      // ------------------------------------------------------------------
      box3f *primBounds = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&primBounds,numPrims*sizeof(box3f)));
      
      size_t ofs = 0;
      for (int i=0;i<geoms.size();i++) {
        UserGeom *geom = (UserGeom *)geoms[i];
        int count = geom->primCount;
        if (!count) continue;

        writePrims<<<divRoundUp(count,1024),1024,0,device->stream>>>
          (prims+ofs,i,count);
        
        void *mySBT = sbt+i*sbtEntrySize;
        void *geomData = ((Geom::SBTHeader *)mySBT)+1;
        ((UserGeomType*)geom->gt)->bounds(device,
                                          geomData,
                                          primBounds+ofs,
                                          count);
        ofs += count;
      }

      device->sync();

      // ------------------------------------------------------------------
      // build the bvh
      // ------------------------------------------------------------------
      if (this->bvhNodes) {
        BARNEY_CUDA_CALL(Free(this->bvhNodes));
        this->bvhNodes = 0;
      }
      cuBQL::bvh3f bvh;
      cuBQL::DeviceMemoryResource memResource;
      cuBQL::BuildConfig buildConfig;
      // buildConfig.maxAllowedLeafSize = 4;
      buildConfig.maxAllowedLeafSize = 1;
      // buildConfig.enableSAH();
      // buildConfig.makeLeafThreshold = 4;
      // SAH (with BARNEY_CONFIG=triSAH=on) at leaf size 1: -2..2.5% on
      // user-geometry scenes for ~30 ms more build; larger leaves are
      // slower (every primitive is a dispatched intersection)
      const bool userSAH = device->triangleSAH;

#if FORCE_HOST_BUILDER
      BARNEY_CUDA_SYNC_CHECK();
      std::vector<cuBQL::box3f> h_boxes(numPrims);
      BARNEY_CUDA_CALL(Memcpy(h_boxes.data(),
                              primBounds,
                              numPrims*sizeof(*primBounds),
                              cudaMemcpyDefault));
      BARNEY_CUDA_SYNC_CHECK();
      cuBQL::cpuBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)h_boxes.data(),
                        numPrims,
                        buildConfig);
      typedef typename cuBQL::BinaryBVH<float,3>::node_t node3f;
      node3f *d_nodes;
      BARNEY_CUDA_CALL(Malloc((void **)&d_nodes,
                              bvh.numNodes*sizeof(*d_nodes)));
      BARNEY_CUDA_CALL(Memcpy(d_nodes,bvh.nodes,
                              bvh.numNodes*sizeof(*d_nodes),
                              cudaMemcpyDefault));
      uint32_t *d_primIDs;
      BARNEY_CUDA_CALL(Malloc((void **)&d_primIDs,
                              numPrims*sizeof(*d_primIDs)));
      BARNEY_CUDA_CALL(Memcpy(d_primIDs,bvh.primIDs,
                              numPrims*sizeof(*d_primIDs),
                              cudaMemcpyDefault));

      delete[] bvh.nodes; bvh.nodes = d_nodes;
      delete[] bvh.primIDs; bvh.primIDs = d_primIDs;
      
#else
      if (userSAH)
      cuBQL::cuda::sahBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)primBounds,
                        numPrims,
                        buildConfig,
                        device->stream,
                        memResource);
      else
# if 1
      cuBQL::gpuBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)primBounds,
                        numPrims,
                        buildConfig,
                        device->stream,
                        memResource);
# endif
      device->sync();
#endif
      BARNEY_CUDA_CALL(Free(primBounds));
      
      // ------------------------------------------------------------------
      // reorder prims, store bvh, and release what we no longer need
      // ------------------------------------------------------------------
      this->bvhNodes = bvh.nodes;
      GeomGroup::Prim *reorderedPrims = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&reorderedPrims,numPrims*sizeof(GeomGroup::Prim)));
      reorderPrims
        <<<divRoundUp(numPrims,1024),1024,0,device->stream>>>
        (reorderedPrims,prims,bvh.primIDs,numPrims);
      
      device->sync();
      BARNEY_CUDA_CALL(Free(prims));
      this->prims = reorderedPrims;
      bvh.primIDs = 0;

      BARNEY_CUDA_CALL(Free(bvh.primIDs));

      // 4-wide BVH over the same (BVH-ordered) leaves
      if (wide4) { BARNEY_CUDA_CALL(Free(wide4)); wide4 = 0; }
      // (not for volumes -- split kinds >= 16, see SplitTraceKinds.h --
      // whose macro-cell walk is slower through the wide hook)
      bool hasVolume = false;
      for (auto g : geoms)
        if (g && ((UserGeomType*)((UserGeom*)g)->gt)->kind >= 16) hasVolume = true;
      if (device->buildWideBVH && bvh.numNodes > 0 && !hasVolume) {
        wide4 = collapseToWide4(device,bvh.nodes,bvh.numNodes,
                                device->wideSAH ? &userWideCosts : 0);
      }
    }
    
    UserGeomGroup::UserGeomGroup(Device *device,
                                 const std::vector<Geom *> &geoms)
      : GeomGroup(device, geoms)
    {}

    UserGeomGroup::~UserGeomGroup()
    {
      if (wide4) {
        SetActiveGPU forDuration(device);
        BARNEY_CUDA_CALL_NOTHROW(Free(wide4));
      }
    }

    GeomGroup::DeviceRecord TrianglesGeomGroup::getRecord() 
    {
      DeviceRecord record;
      record.isTrianglesGroup = true;
      record.sbtEntrySize = sbtEntrySize;
      record.sbt = sbt;
      record.prims = prims;
      record.bvhNodes = bvhNodes;
      record.clusters = clusters;
      record.triV = triV;
      record.wide4 = wide4;
      record.wide4Tmap = wide4Tmap;
      record.tlSubOf = tlSubOf;
      record.tlTopCount = tlTopCount;
      return record;
    }
    
    GeomGroup::DeviceRecord UserGeomGroup::getRecord() 
    {
      DeviceRecord record;
      record.isTrianglesGroup = false;
      record.sbtEntrySize = sbtEntrySize;
      record.sbt = sbt;
      record.prims = prims;
      record.bvhNodes = bvhNodes;
      record.clusters = {};
      record.triV = 0;
      record.wide4 = wide4;
      record.wide4Tmap = 0;
      record.tlSubOf = 0;
      record.tlTopCount = 0;
      return record;
    }

  }
}
