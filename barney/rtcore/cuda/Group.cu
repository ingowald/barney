// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0/

// #define FORCE_HOST_BUILDER 1
// #define CUBQL_CPU_BUILDER_IMPLEMENTATION 1

#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1

#include <algorithm>
#include "rtcore/cudaCommon/Device.h"
#include "rtcore/cuda/Device.h"
#include "rtcore/cuda/Group.h"
#include "rtcore/cuda/Geom.h"

#define BARNEY_DEVICE_PROGRAM 1
#include "rtcore/cuda/TraceInterface.h"

#include "cuBQL/bvh.h"
#include "cuBQL/builder/cuda.h"
/*! w5a: triangle BLAS build (W5aSAH.h, barney's copy of cuBQL's binned
    SAH builder). BARNEY_W5A_BUILDER 0 = cuBQL's sahBuilder as before.
    Measured on blobs (GB200, vs m3, 4.2M / 125M triangles):
    - BARNEY_W5A_DFS 1: prims renumbered in DFS order of the binary BLAS
      (cuBQL numbers them by leaf creation order, level by level, so the
      triangles of one subtree were scattered over the whole triV array
      and the wide collapse could rarely merge leaves): -0.3% / -5.4%
      with 64 bins and no outlier split: the bulk of the gain at 125M
      (L2 locality of the triangle data)
    - BARNEY_W5A_OUTLIER 0.05: prims whose box half area exceeds 5% of
      the scene box's (the blobs ground plane: 2 triangles whose centroids
      bin with the blob bottoms, so their scene-sized box inflated a chain
      of nodes) become the root's first child: SAH 13.4 -> 9.6, wide DP
      cost -12%, -1.6% at 4.2M
    - BARNEY_W5A_BINS 64 (cuBQL 16): -0.2% SAH at 4.2M, -0.5..-1% frame
      at 125M; 32 is as fast, 128 no better
    - BARNEY_W5A_TREELET n: n passes of Karras-Aila treelet restructuring
      (7 leaves): SAH -0.3%, frame unchanged; off
    - BARNEY_W5A_UDFS: DFS prim order for user-geometry BLASes too:
      spheres / mixed -0.3%, blobs unaffected; on (w8 re-measure: -0.29% / -0.22%)
    Env overrides BN_W5A_BINS / OUTLIER / TREELET / DFS / UDFS; BN_W5A_STATS=1
    prints SAH costs and checks the BLAS structure (host, slow). */
#ifndef BARNEY_W5A_BUILDER
# define BARNEY_W5A_BUILDER 1
#endif
#ifndef BARNEY_W5A_BINS
# define BARNEY_W5A_BINS 64
#endif
#ifndef BARNEY_W5A_TREELET
# define BARNEY_W5A_TREELET 0
#endif
#ifndef BARNEY_W5A_DFS
# define BARNEY_W5A_DFS 1
#endif
#ifndef BARNEY_W5A_UDFS
# define BARNEY_W5A_UDFS 1
#endif
#ifndef BARNEY_W5A_OUTLIER
# define BARNEY_W5A_OUTLIER 0.05f
#endif
#if BARNEY_W5A_BUILDER
# include "rtcore/cuda/W5aSAH.h"
#endif
/*! w13c (BARNEY_W13C_RI = default iterations, env BN_W13C_RI): Bittner
    reinsertion on the binary triangle BLAS before the DFS renumbering
    and the wide collapse (W13cReinsert.h) */
#ifndef BARNEY_W13C_RI
# define BARNEY_W13C_RI 0
#endif
#include "rtcore/cuda/W13cReinsert.h"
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
      if (d_deviceRecord) {
        // p7a: forget this world's refill entry (the address can be reused)
        ::BARNEY_NS::rtc::tri::w9bWorlds().erase((const void *)d_deviceRecord);
        BARNEY_CUDA_CALL_NOTHROW(Free(d_deviceRecord));
      }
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
      // an empty group (e.g., all-empty meshes) has empty bounds;
      // keep those empty rather than transforming inf's into NaN's,
      // so the builder drops this instance.
      instBounds[tid]
        = bounds.empty()
        ? box3f()
        : xfmBounds(inst.objectToWorldXfm,bounds);
    }

    void InstanceGroup::setTransforms(const std::vector<affine3f> &newXfms)
    {
      xfms = newXfms;
    }

#ifndef BARNEY_W9B_QBIG
# define BARNEY_W9B_QBIG 4000000u   /* = BARNEY_P4A_QMIN */
#endif
    void InstanceGroup::buildAccel()
    {
      SetActiveGPU forDuration(device);
      
      BARNEY_CUDA_SYNC_CHECK();
      
      // ------------------------------------------------------------------
      // create and upload instance records
      // ------------------------------------------------------------------
      // if no group has any prims there's nothing to trace, and the
      // builder can't handle an input whose boxes are all empty; treat
      // this the same as having no instances at all.
      bool anyPrims = false;
      for (auto group : groups)
        if (((GeomGroup*)group)->numPrims > 0) anyPrims = true;
      int numInstances = anyPrims ? (int)groups.size() : 0;
      std::vector<InstanceRecord> h_instances(numInstances);
      allWide = numInstances > 0;
      bool allQ = numInstances > 0;
      bool anyTri = false, triNotWide = false;
      for (int instID=0;instID<numInstances;instID++) {
        auto &inst = h_instances[instID];
        inst.group = ((GeomGroup*)groups[instID])->getRecord();
        if (!inst.group.isTrianglesGroup || !inst.group.wide4) allWide = false;
#if BARNEY_W4A_QNODE && !BARNEY_P4A_HYBRID
        // m3 walks the quantized copy
        if (!inst.group.wide4q) allWide = false;
#endif
#if BARNEY_W4A_QNODE
        if (!inst.group.wide4q) allQ = false;
#endif
        if (inst.group.isTrianglesGroup) {
          anyTri = true;
          if (!inst.group.wide4) triNotWide = true;
        }
        inst.worldToObjectXfm = rcp(xfms[instID]);
        inst.objectToWorldXfm = xfms[instID];
        inst.ID = instanceIDs.empty()?instID:instanceIDs[instID];
      }
      // p4a: the m3q kernel (quantized walk) iff every BLAS has the copy
#if BARNEY_W9B_REFILL && BARNEY_W4A_QNODE && BARNEY_P4A_HYBRID
      /* w9b: every triangle BLAS gets the quantized copy (BARNEY_W9B_QMIN);
         single-instance worlds walk it (m3rq/m3q), instanced worlds only
         when every BLAS has p4a's size (else the 64-byte walk costs:
         instances +1.5%) */
      /* p7a (BARNEY_P7A_QSPLIT, env BN_P7A_QSPLIT): 1 = single-instance
         worlds too keep p4a's size rule for the non-refill kernels (gen 0
         m3/m3q, gen 2 m19/m19qq): below QBIG they walk the 128-byte
         nodes as in m5, and only the refill kernel walks the 64-byte copy
         (m3rq) */
#ifndef BARNEY_P7A_QSPLIT
# define BARNEY_P7A_QSPLIT 0
#endif
      static int qsplit = -1;
      if (qsplit < 0) {
        const char *e = getenv("BN_P7A_QSPLIT");
        qsplit = e ? atoi(e) : BARNEY_P7A_QSPLIT;
      }
      const bool allQcopy = allQ;   // every BLAS has the 64-byte copy
      if ((numInstances > 1 || qsplit) && ::BARNEY_NS::rtc::tri::refillOn())
        for (int instID=0;instID<numInstances;instID++) {
          const TrianglesGeomGroup *tg
            = dynamic_cast<const TrianglesGeomGroup *>(groups[instID]);
          if (!tg || tg->numWideBuilt < BARNEY_W9B_QBIG) allQ = false;
        }
#else
      const bool allQcopy = allQ;
#endif
      ::BARNEY_NS::rtc::tri::qnAll() = BARNEY_W4A_QNODE && allWide && allQ;
      // w9b/p7a: the refill kernels start in the single BLAS; recorded
      // per world (w9bWorlds, keyed by d_accel below), not process-global
      const int w9bKind = (numInstances == 1 && allWide)
        ? ((BARNEY_W4A_QNODE && allQcopy) ? 2 : 1) : 0;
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
      ::BARNEY_NS::rtc::tri::w9bWorlds()[(const void *)d_accel] = w9bKind;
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
#if BARNEY_W4D_PADREF
      for (int k = 0; k < 4; k++) node.pad[k] = node.ref[k];  // see BARNEY_W4D_PADREF
#endif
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
    /*! w2c (BARNEY_W2C_COSTS, default 1): cLeaf 0.3, cPrim 1.2 after the
        leaf-batch/tie changes made triangle tests relatively cheaper per
        leaf but the DP's 0.8 per prim over-merged (-0.6% / -0.5% frame
        on blobs 4.2M / 125M); 0 = round-12 costs (0.2, 0.8) */
#ifndef BARNEY_W2C_COSTS
# define BARNEY_W2C_COSTS 1
#endif
#if BARNEY_W2C_COSTS
    static const WideCosts triangleWideCosts = { 1.f, 0.3f, 1.2f };
#else
    static const WideCosts triangleWideCosts = { 1.f, 0.2f, 0.8f };
#endif
    /*! user geometry: every prim is a dispatched intersection program,
        so leaves are rarely merged (cPrim 1 is slower than the greedy
        collapse; 2..8 are 0.5-1% faster) */
    static const WideCosts userWideCosts = { 1.f, 0.2f, 4.f };
    /*! w2c: BARNEY_W2C_COSTENV=1 lets BN_W2C_CNODE / BN_W2C_CLEAF /
        BN_W2C_CPRIM override the triangle collapse costs (tuning) */
#ifndef BARNEY_W2C_COSTENV
# define BARNEY_W2C_COSTENV 1
#endif
    static const WideCosts *triCostsPtr()
    {
#if BARNEY_W2C_COSTENV
      static WideCosts c = [](){
        WideCosts r = triangleWideCosts;
        if (const char *e = getenv("BN_W2C_CNODE")) r.cNode = (float)atof(e);
        if (const char *e = getenv("BN_W2C_CLEAF")) r.cLeaf = (float)atof(e);
        if (const char *e = getenv("BN_W2C_CPRIM")) r.cPrim = (float)atof(e);
        return r; }();
      return &c;
#else
      return &triangleWideCosts;
#endif
    }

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

    /*! w13c (env BN_W13C_QDP=kappa, BARNEY_W13C_QDP default): quantization-
        aware collapse costs. A slot's box is stored on its wide parent's
        8-bit grid (step ~ parent extent / 255 per axis, both faces rounded
        outward), so the hit probability of a slot is that of its box
        grown by about one step per axis. The parent is not known when
        the DP prices a subtree; its extent is estimated as kappa x the
        slot's largest extent on every axis (a 4-wide parent is about two
        binary levels up), which penalizes thin and flat boxes the most
        (their quantized slab is many times thicker than the box). */
#ifndef BARNEY_W13C_QDP
# define BARNEY_W13C_QDP 0.f
#endif
    __device__ inline float halfAreaQ(const cuBQL::box3f &b, float kq)
    {
      float dx = b.upper.x-b.lower.x, dy = b.upper.y-b.lower.y,
        dz = b.upper.z-b.lower.z;
      // kq == 0 (default) must leave the area exactly as before, also
      // for infinite/empty boxes (0 * inf would be NaN)
      if (kq != 0.f) {
        const float d = kq*(1.f/255.f)*fmaxf(dx,fmaxf(dy,dz));
        dx += d; dy += d; dz += d;
      }
      return dx*dy+dy*dz+dz*dx;
    }

    /*! w13c (env BN_W13C_LBATCH, BARNEY_W13C_LBATCH default 0): leaf
        price in the collapse DP with the traversal's 2-triangle leaf
        batches: 1 = a leaf of N prims costs ceil(N/2) batches (cPrim x
        2 ceil(N/2): a 1-triangle leaf as much as a 2-triangle one), 2 =
        half way (cPrim x (N + (N odd)/2)) */
#ifndef BARNEY_W13C_LBATCH
# define BARNEY_W13C_LBATCH 0
#endif
    __device__ inline float lbN(uint32_t N, int lb)
    {
      if (lb == 1) return (float)(2u*((N+1u)/2u));
      if (lb == 2) return (float)N + 0.5f*(float)(N & 1u);
      return (float)N;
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
                             WideDP *dp, WideCosts cost, int *err, float kq,
                             int lb)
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
        const float c = halfAreaQ(b.bounds,kq) * (cost.cLeaf + cost.cPrim*lbN(I.N,lb));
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
        const float A = halfAreaQ(bin[p].bounds,kq);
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
          ? A*(cost.cLeaf + cost.cPrim*lbN(I.N,lb)) : INF;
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
#if BARNEY_W4D_PADREF
      for (int k = 0; k < 4; k++) node.pad[k] = node.ref[k];  // see BARNEY_W4D_PADREF
#endif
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
          if (c == 6 || (BARNEY_W4D_PADREF && c == 7)) {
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
    /*! w5a: wide-node relayout after the collapse (port of w4a's
        w4aRelayout; env BN_W5A_WLAYOUT / BARNEY_W5A_WLAYOUT): 1 = top
        8192 nodes BFS, below DFS with sibling groups contiguous; 2 = DFS
        from the root; 0 = level order as emitted. With the DFS prim
        order: mode 1 +0.5% / +0.9%, mode 2 0.0% / -0.3% (off) */
#ifndef BARNEY_W5A_WLAYOUT
# define BARNEY_W5A_WLAYOUT 0
#endif
    static void w5aRelayout(void *wide, uint32_t numWide)
    {
      const char *env = getenv("BN_W5A_WLAYOUT");
      const int mode = env ? atoi(env) : BARNEY_W5A_WLAYOUT;
      if (mode <= 0 || numWide < 2) return;
      const uint32_t TOP = mode == 2 ? 1u : std::min<uint32_t>(numWide,8192u);
      std::vector<WideNode4> h(numWide);
      BARNEY_CUDA_CALL(Memcpy(h.data(),wide,(size_t)numWide*sizeof(WideNode4),
                              cudaMemcpyDefault));
      auto chunk = [&](std::vector<WideNode4> &v, uint32_t i, uint32_t c) -> uint4 &
      { return ((uint4 *)&v[i])[wideSlot16(c,i)]; };
      auto inner = [](uint32_t r)
      { return !(r & WideNode4::LEAF) && r != WideNode4::EMPTY; };
      std::vector<uint32_t> order; order.reserve(numWide);
      for (uint32_t i = 0; i < TOP; i++) order.push_back(i);
      std::vector<uint32_t> st;
      auto emitBelow = [&](uint32_t root) {
        order.push_back(root);
        st.clear(); st.push_back(root);
        while (!st.empty()) {
          const uint32_t n = st.back(); st.pop_back();
          const uint4 r = chunk(h,n,6);
          uint32_t ch[4]; int nc = 0;
          for (uint32_t c : {r.x,r.y,r.z,r.w}) if (inner(c)) ch[nc++] = c;
          for (int k = 0; k < nc; k++) order.push_back(ch[k]);
          for (int k = nc-1; k >= 0; k--) st.push_back(ch[k]);
        }
      };
      for (uint32_t p = 0; p < TOP; p++) {
        const uint4 r = chunk(h,p,6);
        for (uint32_t c : {r.x,r.y,r.z,r.w})
          if (inner(c) && c >= TOP) emitBelow(c);
      }
      if (order.size() != numWide) {
        fprintf(stderr,"#barney: w5a relayout: %zu of %u nodes placed, skipped\n",
                order.size(),numWide);
        return;
      }
      std::vector<uint32_t> newIdx(numWide);
      for (uint32_t p = 0; p < numWide; p++) newIdx[order[p]] = p;
      std::vector<WideNode4> out(numWide);
      for (uint32_t p = 0; p < numWide; p++) {
        const uint32_t o = order[p];
        for (uint32_t c = 0; c < 8; c++) {
          uint4 v = chunk(h,o,c);
          if (c == 6 || (BARNEY_W4D_PADREF && c == 7)) {
            uint32_t *r = &v.x;
            for (int k = 0; k < 4; k++) if (inner(r[k])) r[k] = newIdx[r[k]];
          }
          chunk(out,p,c) = v;
        }
      }
      BARNEY_CUDA_CALL(Memcpy(wide,out.data(),(size_t)numWide*sizeof(WideNode4),
                              cudaMemcpyDefault));
      static bool said = false;
      if (!said) { said = true; printf("#barney: w5a relayout mode %d (%u nodes)\n",mode,numWide); }
    }

    /*! w4a: optional relayout of a wide BVH (env BN_W4A_LAYOUT, host,
        in place): 1 = nodes [0,8192) keep their BFS order (the upper
        levels; BARNEY_PF2_MINNODE relies on small indices there), every
        subtree below is laid out depth first, each node's inner children
        contiguous ("sibling groups" in DFS order); 2 = the same from the
        root; 3 = plain preorder from the root (on the GPU, level by
        level; the host versions 1/2 took 7 s at 125M triangles). Refs rewritten, bank swizzle recomputed. Default
        (BARNEY_W4A_LAYOUT) 3 with the 64-byte quantized nodes (two
        nodes per line: -1.5% at 125M; 2 and 3 measured equal), 0
        otherwise (no effect on 128-byte nodes); env BN_W4A_LAYOUT
        overrides. */
#ifndef BARNEY_P4A_QMIN
# define BARNEY_P4A_QMIN 4000000u
#endif
/* w9b: with the refill kernels (m3r/m3rq) the gen-1 walk is memory /
   latency-bound, and the 64-byte nodes pay off at 4.2M too (blobs 4.2M
   -1.5%): quantize every triangle BLAS of at least this many wide nodes */
#ifndef BARNEY_W9B_QMIN
# define BARNEY_W9B_QMIN 1u
#endif
#ifndef BARNEY_W4A_LAYOUT
# define BARNEY_W4A_LAYOUT ((BARNEY_W4A_QNODE && !BARNEY_WIDE_QUANT) ? 3 : 0)
#endif
#if BARNEY_W4A_LAYOUT && BARNEY_WIDE_QUANT
# error "BARNEY_W4A_LAYOUT reads 128-byte WideNode4s: not with BARNEY_WIDE_QUANT"
#endif
    /*! GPU preorder relayout (mode 3), level by level: subtree sizes
        bottom-up, positions top-down (pos(child k) = pos(parent) + 1 +
        sizes of the earlier inner children), then a permuting copy */
    __device__ inline bool w4aInner(uint32_t r)
    { return !(r & WideNode4::LEAF) && r != WideNode4::EMPTY; }
    __global__ void k_w4aSizes(const WideNode4 *w, uint32_t *size,
                               uint32_t first, uint32_t n)
    {
      const uint32_t t = threadIdx.x + blockIdx.x*blockDim.x;
      if (t >= n) return;
      const uint32_t i = first + t;
      const uint4 r = ((const uint4 *)&w[i])[wideSlot16(6,i)];
      uint32_t sz = 1;
      if (w4aInner(r.x)) sz += size[r.x];
      if (w4aInner(r.y)) sz += size[r.y];
      if (w4aInner(r.z)) sz += size[r.z];
      if (w4aInner(r.w)) sz += size[r.w];
      size[i] = sz;
    }
    __global__ void k_w4aPos(const WideNode4 *w, const uint32_t *size,
                             uint32_t *pos, uint32_t first, uint32_t n)
    {
      const uint32_t t = threadIdx.x + blockIdx.x*blockDim.x;
      if (t >= n) return;
      const uint32_t i = first + t;
      const uint4 r = ((const uint4 *)&w[i])[wideSlot16(6,i)];
      uint32_t p = pos[i] + 1;
      if (w4aInner(r.x)) { pos[r.x] = p; p += size[r.x]; }
      if (w4aInner(r.y)) { pos[r.y] = p; p += size[r.y]; }
      if (w4aInner(r.z)) { pos[r.z] = p; p += size[r.z]; }
      if (w4aInner(r.w)) { pos[r.w] = p; p += size[r.w]; }
    }
    __global__ void k_w4aPermute(const WideNode4 *in, WideNode4 *out,
                                 const uint32_t *pos, uint32_t n)
    {
      const uint32_t i = threadIdx.x + blockIdx.x*blockDim.x;
      if (i >= n) return;
      const uint32_t p = pos[i];
      const uint4 *src = (const uint4 *)&in[i];
      uint4 *dst = (uint4 *)&out[p];
      for (uint32_t c = 0; c < 8; c++) {
        uint4 v = src[wideSlot16(c,i)];
        // chunk 6 = refs; with BARNEY_W4D_PADREF chunk 7 is a copy (p4a)
        if (c == 6 || (BARNEY_W4D_PADREF && c == 7)) {
          if (w4aInner(v.x)) v.x = pos[v.x];
          if (w4aInner(v.y)) v.y = pos[v.y];
          if (w4aInner(v.z)) v.z = pos[v.z];
          if (w4aInner(v.w)) v.w = pos[v.w];
        }
        dst[wideSlot16(c,p)] = v;
      }
    }
    static bool w4aRelayoutGPU(Device *device, void *wide, uint32_t numWide,
                               const std::vector<uint32_t> &levels)
    {
      uint64_t tot = 0;
      for (auto l : levels) tot += l;
      if (levels.empty() || tot != numWide || levels[0] != 1) return false;
      std::vector<uint32_t> first(levels.size());
      uint32_t b = 0;
      for (size_t l = 0; l < levels.size(); l++) { first[l] = b; b += levels[l]; }
      uint32_t *size = 0, *pos = 0;
      WideNode4 *out = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&size,numWide*sizeof(uint32_t)));
      BARNEY_CUDA_CALL(Malloc((void**)&pos,numWide*sizeof(uint32_t)));
      BARNEY_CUDA_CALL(Malloc((void**)&out,(size_t)numWide*sizeof(WideNode4)));
      const WideNode4 *w = (const WideNode4 *)wide;
      for (size_t l = levels.size(); l-- > 0; )
        k_w4aSizes<<<divRoundUp((int)levels[l],128),128,0,device->stream>>>
          (w,size,first[l],levels[l]);
      BARNEY_CUDA_CALL(MemsetAsync(pos,0,sizeof(uint32_t),device->stream));
      for (size_t l = 0; l < levels.size(); l++)
        k_w4aPos<<<divRoundUp((int)levels[l],128),128,0,device->stream>>>
          (w,size,pos,first[l],levels[l]);
      k_w4aPermute<<<divRoundUp((int)numWide,128),128,0,device->stream>>>
        (w,out,pos,numWide);
      BARNEY_CUDA_CALL(MemcpyAsync(wide,out,(size_t)numWide*sizeof(WideNode4),
                                   cudaMemcpyDefault,device->stream));
      device->sync();
      BARNEY_CUDA_CALL(Free(size));
      BARNEY_CUDA_CALL(Free(pos));
      BARNEY_CUDA_CALL(Free(out));
      return true;
    }

    static void w4aRelayout(Device *device, void *wide, uint32_t numWide,
                            const std::vector<uint32_t> &levels)
    {
      const char *env = getenv("BN_W4A_LAYOUT");
      const int mode = env ? atoi(env) : BARNEY_W4A_LAYOUT;
      if (mode <= 0 || numWide < 2) return;
      if (mode == 3 && w4aRelayoutGPU(device,wide,numWide,levels)) {
        static bool said = false;
        if (!said) { said = true; printf("#barney: w4a relayout mode 3 (GPU, %u nodes)\n",numWide); }
        return;
      }
      const uint32_t TOP = mode >= 2 ? 1u : std::min<uint32_t>(numWide,8192u);
      std::vector<WideNode4> h(numWide);
      BARNEY_CUDA_CALL(Memcpy(h.data(),wide,(size_t)numWide*sizeof(WideNode4),
                              cudaMemcpyDefault));
      auto chunk = [&](std::vector<WideNode4> &v, uint32_t i, uint32_t c) -> uint4 &
      { return ((uint4 *)&v[i])[wideSlot16(c,i)]; };
      auto inner = [](uint32_t r)
      { return !(r & WideNode4::LEAF) && r != WideNode4::EMPTY; };
      std::vector<uint32_t> order; order.reserve(numWide);
      for (uint32_t i = 0; i < TOP; i++) order.push_back(i);
      std::vector<uint32_t> st;
      auto emitBelow = [&](uint32_t root) {
        if (mode == 3) {
          // 3: plain preorder (a node, then its first child's subtree)
          st.clear(); st.push_back(root);
          while (!st.empty()) {
            const uint32_t n = st.back(); st.pop_back();
            order.push_back(n);
            const uint4 r = chunk(h,n,6);
            const uint32_t c4[4] = {r.x,r.y,r.z,r.w};
            for (int k = 3; k >= 0; k--) if (inner(c4[k])) st.push_back(c4[k]);
          }
          return;
        }
        order.push_back(root);
        st.clear(); st.push_back(root);
        while (!st.empty()) {
          const uint32_t n = st.back(); st.pop_back();
          const uint4 r = chunk(h,n,6);
          uint32_t ch[4]; int nc = 0;
          for (uint32_t c : {r.x,r.y,r.z,r.w}) if (inner(c)) ch[nc++] = c;
          for (int k = 0; k < nc; k++) order.push_back(ch[k]);
          for (int k = nc-1; k >= 0; k--) st.push_back(ch[k]);
        }
      };
      for (uint32_t p = 0; p < TOP; p++) {
        const uint4 r = chunk(h,p,6);
        for (uint32_t c : {r.x,r.y,r.z,r.w})
          if (inner(c) && c >= TOP) emitBelow(c);
      }
      if (order.size() != numWide) {
        fprintf(stderr,"#barney: w4a relayout: %zu of %u nodes placed, skipped\n",
                order.size(),numWide);
        return;
      }
      std::vector<uint32_t> newIdx(numWide);
      for (uint32_t p = 0; p < numWide; p++) newIdx[order[p]] = p;
      std::vector<WideNode4> out(numWide);
      for (uint32_t p = 0; p < numWide; p++) {
        const uint32_t o = order[p];
        for (uint32_t c = 0; c < 8; c++) {
          uint4 v = chunk(h,o,c);
          if (c == 6 || (BARNEY_W4D_PADREF && c == 7)) {
            uint32_t *r = &v.x;
            for (int k = 0; k < 4; k++) if (inner(r[k])) r[k] = newIdx[r[k]];
          }
          chunk(out,p,c) = v;
        }
      }
      BARNEY_CUDA_CALL(Memcpy(wide,out.data(),(size_t)numWide*sizeof(WideNode4),
                              cudaMemcpyDefault));
      static bool said = false;
      if (!said) { said = true; printf("#barney: w4a relayout mode %d (%u nodes)\n",mode,numWide); }
    }

/* w11d (BARNEY_W11D_QFLAT): a child that is flat on an axis (lo == hi,
   the blobs ground plane leaf at the root: y = 0) is put exactly on a
   grid line of that axis (scale with 8 significant bits, so F*scale and
   origin' = v - F*scale are exact): its quantized slab is then the
   plane itself instead of a slab up to one step (root: ~0.01) thick, so
   secondary rays leaving the ground (offset 1e-4 above it) no longer
   visit the plane leaf (gen 1: -15% leaf visits, 4.2M and 125M). Falls
   back to the default grid if the value cannot be made exact or the
   aligned grid does not fit the node. */
#ifndef BARNEY_W11D_QFLAT
# define BARNEY_W11D_QFLAT 1
#endif
/* w13c (BARNEY_W13C_QFIX): QFLAT's latent coarse-node case. A flat child
   at the node's bottom (thickDown, aligned index 0) has no grid line
   below it for the one-step slab: the verification failed, every QFLAT
   try grew the step by 2^-7, and after 64 tries the node fell back to a
   1.65x coarser default grid. Fix: such a child is aligned at index 1
   (one free step below), and if QFLAT gives up anyway the step is reset
   to its initial value. */
#ifndef BARNEY_W13C_QFIX
# define BARNEY_W13C_QFIX 1
#endif
    __device__ unsigned long long g_w13cQ[4];
#if BARNEY_W4A_QNODE
    /*! w4a: 64-byte quantized copy of the (128-byte, swizzled) wide BVH,
        same indices and refs (see WideNode4Q2). Child boxes rounded
        outward (verified with fmaf(q,2^e,origin)); err on failure */
    __global__ void k_quantWide(const WideNode4 *wide, WideNode4Q2 *q,
                                uint32_t n, int *err, int qflatOff, int qfixOff)
    {
      const uint32_t i = threadIdx.x + blockIdx.x*blockDim.x;
      if (i >= n) return;
      WideNode4 w;
      const float4 *src = (const float4 *)&wide[i];
      float4 *dst = (float4 *)&w;
      for (int c = 0; c < 8; c++) dst[c] = src[wideSlot16(c,i)];
      bool valid[4];
      float U[2][3] = {{ 1e30f, 1e30f, 1e30f },{ -1e30f,-1e30f,-1e30f }};
      for (int k = 0; k < 4; k++) {
        valid[k] = w.ref[k] != WideNode4::EMPTY;
        if (!valid[k]) continue;
        for (int a = 0; a < 3; a++) {
          U[0][a] = fminf(U[0][a],w.lo[a][k]);
          U[1][a] = fmaxf(U[1][a],w.hi[a][k]);
        }
      }
      uint32_t lo[3] = {0,0,0}, hi[3] = {0,0,0};
      float org[3], scl[3];
      for (int a = 0; a < 3; a++) {
        const float o = (U[0][a] <= U[1][a]) ? U[0][a] : 0.f;
        const float ext = fmaxf(U[1][a]-o,0.f);
        int e; frexpf(fmaxf(ext,1e-30f)/255.f,&e);
        e = max(e,-100);
#if BARNEY_W4A_QFINE && BARNEY_W4A_QOFS
        // step = ext/255 (any float, not a power of two: on average a
        // 1.4x finer grid); grown by 2^-7 per failed verification
        float stepF = fmaxf(ext*(1.f/255.f)*(1.f+1e-6f),pow2f(-100));
        const float stepF0 = stepF;
        int tries = 0;
#endif
#if BARNEY_W11D_QFLAT && BARNEY_W4A_QFINE
        bool hasFlat = false; float flatV = 0.f; int flatK = -1;
        for (int k = 0; k < 4; k++)
          if (valid[k] && !hasFlat && w.lo[a][k] == w.hi[a][k]
              && w.lo[a][k] >= o && w.lo[a][k] <= U[1][a]) {
            hasFlat = true; flatV = w.lo[a][k]; flatK = k;
          }
        // thicken away from the node's bulk (ground plane: downward)
        const bool thickDown = hasFlat && (flatV - o) <= (U[1][a] - flatV);
#endif
        while (true) {
#if BARNEY_W4A_QFINE && BARNEY_W4A_QOFS
          const float s0 = stepF;
          const float S = stepF*32768.f;
          float Sx = S, sx = s0;
#else
          const float s = pow2f(e);
          const float S = pow2f(e+15);
#endif
#if BARNEY_W4A_QOFS
          // origin' = o - S, rounded down so that decode(0) <= o
          float oq = o - S;
          while (fmaf(1.f,S,oq) > o) oq = nextafterf(oq,-INFINITY);
#if BARNEY_W11D_QFLAT && BARNEY_W4A_QFINE
          float alignQ = -1.f;
          if (hasFlat && tries < 64 && !qflatOff) {
            // S rounded up to 8 significant bits (step s = S/32768 is
            // then exact too), the flat value at grid index qv
            const uint32_t Sb = __float_as_uint(S);
            const uint32_t Su = (Sb & 0xffffu) ? ((Sb | 0xffffu) + 1u) : Sb;
            const float S8 = __uint_as_float(Su);
            const float s8 = S8*(1.f/32768.f);
            float qv = ceilf((flatV - o)/s8);
            if (BARNEY_W13C_QFIX && !qfixOff && thickDown && qv < 1.f) qv = 1.f;
            if (qv >= 0.f && qv <= 255.f) {
              const double FS = (1.0 + (double)qv/32768.0)*(double)S8;
              const double od = (double)flatV - FS;
              const float o8 = (float)od;
              if ((double)o8 == od && fmaf(1.f,S8,o8) <= o
                  && fmaf(1.f + qv*(1.f/32768.f),S8,o8) == flatV) {
                Sx = S8; sx = s8; oq = o8; alignQ = qv;
                // exact face moved by 1.5x the traversal's decode error
                // bound (2^-23 S: t = F*R + C, two roundings of |S*rcp|)
                // toward the node's bulk: grazing hits near the plane's
                // edges stay inside the slab, rays leaving the plane at
                // the bounce offset (1e-4) still miss it at the root
                const float dlt = S8*(1.5f/8388608.f);
                oq = thickDown ? __fadd_ru(oq,dlt) : __fadd_rd(oq,-dlt);
              }
            }
          }
#endif
#if BARNEY_W4A_QFINE
          const float s = sx;
          const float SS = Sx;
#else
          const float SS = S;
#endif
          // decode exactly as traversal's t = F*R + C: F*S + origin'
          auto dec = [&](float q) { return fmaf(1.f + q*(1.f/32768.f),SS,oq); };
#else
          const float oq = o;
          auto dec = [&](float q) { return fmaf(q,s,o); };
#endif
          bool ok = true;
          uint32_t L = 0, H = 0;
          for (int k = 0; k < 4 && ok; k++) {
            uint32_t ql = 255, qh = 0;
            if (valid[k]) {
              float lq = fmaxf(floorf((w.lo[a][k]-o)/s),0.f);
              float hq = fmaxf(ceilf ((w.hi[a][k]-o)/s),0.f);
              while (lq > 0.f && dec(lq) > w.lo[a][k]) lq -= 1.f;
              while (hq <= 255.f && dec(hq) < w.hi[a][k]) hq += 1.f;
#if BARNEY_W11D_QFLAT && BARNEY_W4A_QFINE && BARNEY_W4A_QOFS
              if (k == flatK && alignQ >= 0.f) {
                // the plane's face on the side of the node's bulk is
                // exact; the slab is one step thick on the other side
                // (an exactly flat slab loses grazing hits at the
                // plane's edges: decode error of the entry t)
                if (thickDown && alignQ >= 1.f) { lq = alignQ - 1.f; hq = alignQ; }
                else if (alignQ <= 254.f)       { lq = alignQ; hq = alignQ + 1.f; }
              }
#endif
              if (dec(lq) > w.lo[a][k] || hq > 255.f) { ok = false; break; }
              ql = (uint32_t)lq; qh = (uint32_t)hq;
            }
            L |= ql << (8*k); H |= qh << (8*k);
          }
#if BARNEY_W4A_QOFS && BARNEY_W4A_QFINE
          if (ok) {
            lo[a] = L; hi[a] = H; org[a] = oq; scl[a] = SS;
# if BARNEY_W11D_QFLAT
            if (hasFlat) {
              atomicAdd(&g_w13cQ[0],1ull);                  // flat axes
              if (alignQ < 0.f) atomicAdd(&g_w13cQ[1],1ull);  // QFLAT gave up
              atomicAdd(&g_w13cQ[2],(unsigned long long)tries);
            }
# endif
            break;
          }
#else
          if (ok) { lo[a] = L; hi[a] = H; org[a] = oq; scl[a] = S; break; }
#endif
#if BARNEY_W4A_QFINE && BARNEY_W4A_QOFS
          stepF *= (1.f + 1.f/128.f);
          ++tries;
# if BARNEY_W11D_QFLAT && BARNEY_W4A_QFINE
          if (BARNEY_W13C_QFIX && !qfixOff && hasFlat && tries == 64) stepF = stepF0;
# endif
          if (tries > 2000 || !(stepF < 1e30f)) { *err = 1; org[a] = o; scl[a] = S; break; }
#else
          if (++e > 100) { *err = 1; org[a] = o; scl[a] = S; break; }
#endif
        }
      }
      uint4 c[4];
      // every chunk holds words of the first slab FFMAs (the refs too):
      // ptxas then issues all four loads before the box test
      /* p7a: empty slots get the ref of a one-triangle leaf at soup slot
         0 instead of EMPTY. Their box (lo 255 > hi 0) is inverted by only
         255/32768 of the node scale, so for a tiny node a ray passing
         close to the node's min corner can see tin - tout below the
         w9a SATSEL margin (sat(tin-tout)*2^127 < 2^100, or the FADD
         underflows) or even tin <= tout after rounding: the slot passes
         the box test. EMPTY (0x7fffffff, no LEAF bit) was then descended
         as node 2^31-1 (out of bounds). Triangle 0 belongs to this BLAS,
         so testing it is always correct (closest and any hit), costs
         nothing on the common path, and covers every walk of this copy
         (m3q, m3rq, m19qq) */
      uint32_t qref[4];
      for (int k = 0; k < 4; k++)
        qref[k] = (w.ref[k] == WideNode4::EMPTY)
          ? (WideNode4::LEAF | (1u << WideNode4::OFS_BITS)) : w.ref[k];
      c[0] = make_uint4(qref[0],qref[1],lo[0],hi[0]);
      c[1] = make_uint4(qref[2],qref[3],lo[1],hi[1]);
      c[2] = make_uint4(lo[2],hi[2],__float_as_uint(scl[0]),__float_as_uint(scl[1]));
      c[3] = make_uint4(__float_as_uint(org[0]),__float_as_uint(org[1]),
                        __float_as_uint(org[2]),__float_as_uint(scl[2]));
      for (int k = 0; k < 4; k++) q[i].c[wideQSlot16(k,i)] = c[k];
    }

    void *quantizeWide4(Device *device, const void *wide, uint32_t numWide)
    {
      if (!wide || !numWide) return 0;
      WideNode4Q2 *q = 0;
      int *d_err = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&q,(size_t)numWide*sizeof(WideNode4Q2)));
      BARNEY_CUDA_CALL(Malloc((void**)&d_err,sizeof(int)));
      BARNEY_CUDA_CALL(Memset(d_err,0,sizeof(int)));
      k_quantWide<<<divRoundUp((int)numWide,128),128,0,device->stream>>>
        ((const WideNode4 *)wide,q,numWide,d_err,
         getenv("BN_W11D_QFLAT") ? (atoi(getenv("BN_W11D_QFLAT")) == 0) : 0,
         getenv("BN_W13C_QFIX") ? (atoi(getenv("BN_W13C_QFIX")) == 0) : 0);
      int err = 0;
      if (getenv("BN_W13C_QSTATS")) {
        unsigned long long h[4];
        cudaStreamSynchronize(device->stream);
        cudaMemcpyFromSymbol(h,g_w13cQ,sizeof(h));
        printf("#w13c: quantized %u nodes: flat-child axes %llu, QFLAT gave up %llu, total extra tries %llu\n",
               numWide,h[0],h[1],h[2]);
        memset(h,0,sizeof(h));
        cudaMemcpyToSymbol(g_w13cQ,h,sizeof(h));
      }
      BARNEY_CUDA_CALL(MemcpyAsync(&err,d_err,sizeof(int),cudaMemcpyDefault,device->stream));
      device->sync();
      BARNEY_CUDA_CALL(Free(d_err));
      if (err) {
        fprintf(stderr,"#barney: w4a quantized wide BVH failed, m3 disabled\n");
        BARNEY_CUDA_CALL(Free(q));
        return 0;
      }
      return q;
    }
#endif

    void *collapseToWide4(Device *device, const cuBQL::bvh3f::Node *bin,
                          uint32_t numNodes, const WideCosts *sah = 0,
                          uint32_t *numWide = 0,
                          std::vector<uint32_t> *levelSizes = 0)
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
          (bin,numNodes,parent,arrived,dp,*sah,d_err,
           getenv("BN_W13C_QDP") ? (float)atof(getenv("BN_W13C_QDP")) : (float)BARNEY_W13C_QDP,
           getenv("BN_W13C_LBATCH") ? atoi(getenv("BN_W13C_LBATCH")) : BARNEY_W13C_LBATCH);
        int err = 0;
        BARNEY_CUDA_CALL(MemcpyAsync(&err,d_err,sizeof(int),
                                     cudaMemcpyDefault,device->stream));
        device->sync();
        BARNEY_CUDA_CALL(Free(parent));
        BARNEY_CUDA_CALL(Free(arrived));
        BARNEY_CUDA_CALL(Free(d_err));
        if (err) { BARNEY_CUDA_CALL(Free(dp)); return 0; }
        if (getenv("BN_W5A_STATS")) {
          WideDP r; cuBQL::bvh3f::Node root;
          BARNEY_CUDA_CALL(Memcpy(&r,dp,sizeof(r),cudaMemcpyDefault));
          BARNEY_CUDA_CALL(Memcpy(&root,bin,sizeof(root),cudaMemcpyDefault));
          const auto &b = root.bounds;
          const float A = (b.upper.x-b.lower.x)*(b.upper.y-b.lower.y)
            + (b.upper.y-b.lower.y)*(b.upper.z-b.lower.z)
            + (b.upper.z-b.lower.z)*(b.upper.x-b.lower.x);
          printf("#w5a: wide DP cost %.4f (costs %.2f/%.2f/%.2f, %u binary nodes)\n",
                 r.C[0]/A,sah->cNode,sah->cLeaf,sah->cPrim,numNodes);
        }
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
        if (levelSizes) levelSizes->push_back((uint32_t)n);
        base += n;
        n = nNext;
        cur = 1-cur;
      }
      int err = 0;
      BARNEY_CUDA_CALL(Memcpy(&err,d_err,sizeof(int),cudaMemcpyDefault));
      void *wide = 0;
      if (ok && !err) {
        if (numWide) *numWide = (uint32_t)base;
        if (getenv("BN_W5A_STATS")) printf("#w5a: %u wide nodes\n",base);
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
#if BARNEY_W4A_QNODE
      if (wide4q) {
        SetActiveGPU forDuration(device);
        BARNEY_CUDA_CALL_NOTHROW(Free(wide4q));
      }
#endif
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
#if BARNEY_W8_SOUPHIT
      // w8: the prim record in the w words (W8Locality.h); e2.w stays 0
      triV[3*i+0] = make_float4(v0.x,v0.y,v0.z,__uint_as_float((uint32_t)prim.geomID));
      triV[3*i+1] = make_float4(e1.x,e1.y,e1.z,__uint_as_float((uint32_t)prim.primID));
#else
      triV[3*i+0] = make_float4(v0.x,v0.y,v0.z,0.f);
      triV[3*i+1] = make_float4(e1.x,e1.y,e1.z,0.f);
#endif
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

/* w11d: early split clipping of the triangle BLAS references
   (W11dSplit.h); BARNEY_W11D_ESC 1 = on, env BN_W11D_ESC =
   "alpha,minFrac,maxDepth,budget" overrides (maxDepth 0 = off) */
#ifndef BARNEY_W11D_ESC
# define BARNEY_W11D_ESC 0
#endif
#ifndef BARNEY_W11D_ALPHA
# define BARNEY_W11D_ALPHA 4.f
#endif
#ifndef BARNEY_W11D_MINFRAC
# define BARNEY_W11D_MINFRAC 2.f
#endif
#ifndef BARNEY_W11D_DEPTH
# define BARNEY_W11D_DEPTH 3
#endif
#ifndef BARNEY_W11D_BUDGET
# define BARNEY_W11D_BUDGET 0.05f
#endif
#include "rtcore/cuda/W11dSplit.h"

    /*! number of triangles a given triangles geom will contribute to
        its group; zero for geoms that lack vertices or indices */
    static int numUsableTriangles(TrianglesGeom *geom)
    {
      if (!geom) return 0;
      if (!geom->vertices || geom->numVertices <= 0) return 0;
      if (!geom->indices  || geom->numIndices  <= 0) return 0;
      return geom->numIndices;
    }

    /*! creates a (device-side) BVH that contains no primitives, for
        groups without any (usable) prims. Traversal does not
        bounds-test the root of a BLAS, so this is a root inner node
        with two empty-bounds leaf children that no ray will ever
        enter. */
    static cuBQL::bvh3f::Node *createEmptyBVH()
    {
      using Node = cuBQL::bvh3f::Node;
      Node h_nodes[3];
      for (int i=0;i<3;i++) {
        h_nodes[i].bounds.set_empty();
        h_nodes[i].admin.offsetAndCountBits = 0;
      }
      h_nodes[0].admin.offset = 1;
      h_nodes[0].admin.count  = 0;
      for (int i=1;i<3;i++) {
        h_nodes[i].admin.offset = 0;
        h_nodes[i].admin.count  = 1;
      }
      Node *d_nodes = 0;
      BARNEY_CUDA_CALL(Malloc((void **)&d_nodes,sizeof(h_nodes)));
      BARNEY_CUDA_CALL(Memcpy(d_nodes,h_nodes,sizeof(h_nodes),
                              cudaMemcpyDefault));
      return d_nodes;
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
        // geoms without vertices or indices are allowed; they simply
        // won't contribute any prims (see numUsableTriangles())
        header->triangles.vertices
          = numUsableTriangles(geom)
          ? (const vec3f*)geom->vertices->getDD()
          : nullptr;
        header->triangles.indices
          = numUsableTriangles(geom)
          ? (const vec3i*)geom->indices->getDD()
          : nullptr;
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
        numPrims += numUsableTriangles(geom);
      }
      if (prims) { BARNEY_CUDA_CALL(Free(prims)); prims = 0; }
      if (this->bvhNodes) {
        BARNEY_CUDA_CALL(Free(this->bvhNodes));
        this->bvhNodes = 0;
      }
      if (numPrims == 0) {
        // nothing to build a bvh over (no geoms, or only empty
        // ones) - store a bvh that no ray will ever hit, and done.
        // (drop the previous build's wide/cluster data: the trace
        // kernels then take the generic path for this group)
        freeClusterBLAS();
        if (triV) { BARNEY_CUDA_CALL(Free(triV)); triV = 0; }
        if (wide4) { BARNEY_CUDA_CALL(Free(wide4)); wide4 = 0; }
        if (wide4Tmap) { BARNEY_CUDA_CALL(Free(wide4Tmap)); wide4Tmap = 0; }
#if BARNEY_W4A_QNODE
        if (wide4q) { BARNEY_CUDA_CALL(Free(wide4q)); wide4q = 0; }
#endif
        if (tlSubOf) { BARNEY_CUDA_CALL(Free(tlSubOf)); tlSubOf = 0; }
        numWideBuilt = 0;
        this->bvhNodes = createEmptyBVH();
        device->sync();
        return;
      }
      BARNEY_CUDA_CALL(Malloc((void**)&prims,numPrims*sizeof(Prim)));

      BARNEY_CUDA_SYNC_CHECK();
      // ------------------------------------------------------------------
      // write geom/prim descriptors
      // ------------------------------------------------------------------
      size_t ofs = 0;
      for (int i=0;i<geoms.size();i++) {
        TrianglesGeom *geom = (TrianglesGeom *)geoms[i];
        int count = numUsableTriangles(geom);
        if (count == 0) continue;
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
      // w11d: split references (same prim record and vertices per piece)
      if (device->triangleSAH && !device->buildClusterBLAS)
        w11d::split(device,primBounds,prims,numPrims,sbt,sbtEntrySize);
      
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
#if BARNEY_W2C_COSTENV
      if (const char *e = getenv("BN_W2C_BLEAF")) buildConfig.maxAllowedLeafSize = atoi(e);
      if (const char *e = getenv("BN_W2C_BMLT"))  buildConfig.makeLeafThreshold  = atoi(e);
#endif
      cuBQL::DeviceMemoryResource memResource;

      BARNEY_CUDA_SYNC_CHECK();

#if BARNEY_W5A_BUILDER
      if (device->triangleSAH) {
        int bins = BARNEY_W5A_BINS;
        float outlier = BARNEY_W5A_OUTLIER;
        if (const char *e = getenv("BN_W5A_BINS")) bins = atoi(e);
        if (const char *e = getenv("BN_W5A_OUTLIER")) outlier = (float)atof(e);
        const cuBQL::box_t<float,3> *pb = (const cuBQL::box_t<float,3>*)primBounds;
        int nl = 0;
        if (bins >= 128)
          nl = cuBQL::w5aSAH::build<128>(bvh,pb,numPrims,buildConfig,device->stream,memResource,outlier);
        else if (bins >= 64)
          nl = cuBQL::w5aSAH::build<64>(bvh,pb,numPrims,buildConfig,device->stream,memResource,outlier);
        else if (bins >= 32)
          nl = cuBQL::w5aSAH::build<32>(bvh,pb,numPrims,buildConfig,device->stream,memResource,outlier);
        else
          nl = cuBQL::w5aSAH::build<16>(bvh,pb,numPrims,buildConfig,device->stream,memResource,outlier);
        {
          int riIters = BARNEY_W13C_RI;
          if (const char *e = getenv("BN_W13C_RI")) riIters = atoi(e);
          if (riIters > 0 || getenv("BN_W13C_MIRROR")) w13cReinsert(bvh,riIters,device->stream);
        }
        int tlPasses = BARNEY_W5A_TREELET;
        if (const char *e = getenv("BN_W5A_TREELET")) tlPasses = atoi(e);
        unsigned long long tlChanged = 0;
        int dfs = BARNEY_W5A_DFS;
        if (const char *e = getenv("BN_W5A_DFS")) dfs = atoi(e);
        if (tlPasses > 0 || dfs)
          tlChanged = cuBQL::w5aSAH::treeletOptimize(bvh,tlPasses,dfs != 0,device->stream,memResource);
        if (getenv("BN_W5A_STATS")) {
          printf("#w5a: treelet passes %i, %llu treelets restructured\n",tlPasses,tlChanged);
          std::vector<cuBQL::bvh3f::Node> hn(bvh.numNodes);
          BARNEY_CUDA_CALL(Memcpy(hn.data(),bvh.nodes,bvh.numNodes*sizeof(hn[0]),cudaMemcpyDefault));
          auto ha = [](const cuBQL::box3f &b) {
            const double dx = b.upper.x-b.lower.x, dy = b.upper.y-b.lower.y, dz = b.upper.z-b.lower.z;
            return dx*dy+dy*dz+dz*dx; };
          double h_sum[2] = {0,0};
          for (uint32_t i = 0; i < bvh.numNodes; i++) {
            if (i == 1) continue;
            if (hn[i].admin.count) h_sum[1] += ha(hn[i].bounds)*hn[i].admin.count;
            else h_sum[0] += ha(hn[i].bounds);
          }
          const double A = ha(hn[0].bounds);
          { // structure check: every node reached once, prims covered once, bounds nested
            std::vector<uint8_t> seen(bvh.numNodes,0), pseen(bvh.numPrims,0);
            std::vector<uint32_t> st; st.push_back(0);
            size_t bad = 0, nv = 0, np = 0;
            std::vector<uint32_t> hp(bvh.numPrims);
            BARNEY_CUDA_CALL(Memcpy(hp.data(),bvh.primIDs,bvh.numPrims*sizeof(uint32_t),cudaMemcpyDefault));
            while (!st.empty()) {
              const uint32_t x = st.back(); st.pop_back();
              if (x >= bvh.numNodes || seen[x]++) { bad++; continue; }
              nv++;
              const auto &nd = hn[x];
              if (nd.admin.count) {
                for (uint32_t k = 0; k < nd.admin.count; k++) {
                  const uint64_t o = nd.admin.offset+k;
                  if (o >= bvh.numPrims || pseen[hp[o]]++) bad++; else np++;
                }
              } else {
                for (int k = 0; k < 2; k++) {
                  const uint32_t c = (uint32_t)nd.admin.offset+k;
                  if (c >= bvh.numNodes) { bad++; continue; }
                  const auto &cb = hn[c].bounds;
                  if (cb.lower.x < nd.bounds.lower.x || cb.upper.x > nd.bounds.upper.x ||
                      cb.lower.y < nd.bounds.lower.y || cb.upper.y > nd.bounds.upper.y ||
                      cb.lower.z < nd.bounds.lower.z || cb.upper.z > nd.bounds.upper.z) bad++;
                  st.push_back(c);
                }
              }
            }
            printf("#w5a: check: %zu nodes reached of %u, %zu prims, %zu errors\n",nv,bvh.numNodes,np,bad);
          }
          printf("#w5a: tri BLAS %i prims, bins %i, outliers %i: binary nodes %u, SAH inner %.3f + prims %.3f = %.3f\n",
                 numPrims,bins,nl,bvh.numNodes,h_sum[0]/A,h_sum[1]/A,(h_sum[0]+h_sum[1])/A);
        }
      } else
#else
      if (device->triangleSAH)
        cuBQL::cuda::sahBuilder(bvh,
                                (const cuBQL::box_t<float,3>*)primBounds,
                                numPrims,
                                buildConfig,
                                device->stream,
                                memResource);
      else
#endif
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
      std::vector<uint32_t> wideLevels;
      if (device->buildWideBVH && triV && bvh.numNodes > 0)
        wide4 = collapseToWide4(device,bvh.nodes,bvh.numNodes,
                                device->wideSAH ? triCostsPtr() : 0,
                                &numWide,&wideLevels);
      if (wide4 && numWide) w5aRelayout(wide4,numWide);
#if BARNEY_W4A_QNODE
      if (wide4q) { BARNEY_CUDA_CALL(Free(wide4q)); wide4q = 0; }
#endif
      // w4a: preorder relayout (default with the quantized nodes); its GPU
      // mode reads the BFS level sizes, so not after a w5a relayout
      // p4a (BARNEY_P4A_HYBRID): quantized copy + relayout only for a
      // BLAS of at least QMIN wide nodes (env BN_P4A_QMIN)
#if BARNEY_W4A_QNODE && BARNEY_P4A_HYBRID
#if BARNEY_W9B_REFILL
      // p7a: BN_W9B=0 keeps m5's (p4a) size rule
      uint32_t qMin = ::BARNEY_NS::rtc::tri::refillOn() ? BARNEY_W9B_QMIN : BARNEY_P4A_QMIN;
#else
      uint32_t qMin = BARNEY_P4A_QMIN;
#endif
      if (const char *e = getenv("BN_P4A_QMIN")) qMin = (uint32_t)atol(e);
      const bool wantQ = numWide >= qMin;
      numWideBuilt = numWide;
      if (getenv("BN_P4A_STATS"))
        printf("#p4a: tri BLAS %u wide nodes, quantized copy %s\n",numWide,wantQ ? "yes" : "no");
#else
      const bool wantQ = true;
#endif
      {
        const char *e5 = getenv("BN_W5A_WLAYOUT");
        const int w5 = e5 ? atoi(e5) : BARNEY_W5A_WLAYOUT;
        if (wide4 && numWide && w5 <= 0 && wantQ)
          w4aRelayout(device,wide4,numWide,wideLevels);
      }
#if BARNEY_TRI_TREELET
      if (tlSubOf) { BARNEY_CUDA_CALL(Free(tlSubOf)); tlSubOf = 0; }
      tlTopCount = 0;
      if (wide4 && numWide) treeletRelayout(device,wide4,numWide,tlSubOf,tlTopCount);
#endif
#if BARNEY_TRI_ASYNC_TMA
      if (wide4 && numWide) wide4Tmap = makeWideTensorMap(wide4,numWide);
#endif
#if BARNEY_W4A_QNODE
      if (wide4 && numWide && wantQ) wide4q = quantizeWide4(device,wide4,numWide);
#endif
    }
    



    /*! number of prims a given user geom will contribute to its
        group; zero for null or empty geoms */
    static int numUsablePrims(UserGeom *geom)
    {
      if (!geom || geom->primCount <= 0) return 0;
      return geom->primCount;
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
        numPrims += numUsablePrims(geom);
      }
      
      if (prims) { BARNEY_CUDA_CALL(Free(prims)); prims = 0; }
      if (this->bvhNodes) {
        BARNEY_CUDA_CALL(Free(this->bvhNodes));
        this->bvhNodes = 0;
      }
      if (numPrims == 0) {
        // nothing to build a bvh over (no geoms, or only empty
        // ones) - store a bvh that no ray will ever hit, and done.
        if (wide4) { BARNEY_CUDA_CALL(Free(wide4)); wide4 = 0; }
        this->bvhNodes = createEmptyBVH();
        device->sync();
        return;
      }
      BARNEY_CUDA_CALL(Malloc((void**)&prims,numPrims*sizeof(Prim)));

      // ------------------------------------------------------------------
      // write geom/prim descriptors and bounding boxes
      // ------------------------------------------------------------------
      box3f *primBounds = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&primBounds,numPrims*sizeof(box3f)));
      
      size_t ofs = 0;
      for (int i=0;i<geoms.size();i++) {
        UserGeom *geom = (UserGeom *)geoms[i];
        int count = numUsablePrims(geom);
        if (count == 0) continue;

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
      if (userSAH) {
      cuBQL::cuda::sahBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)primBounds,
                        numPrims,
                        buildConfig,
                        device->stream,
                        memResource);
#if BARNEY_W5A_BUILDER
        int udfs = BARNEY_W5A_UDFS;
        if (const char *e = getenv("BN_W5A_UDFS")) udfs = atoi(e);
        if (udfs)
          cuBQL::w5aSAH::treeletOptimize(bvh,0,true,device->stream,memResource);
#endif
      } else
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
#if BARNEY_W4A_QNODE
      record.wide4q = wide4q;
#endif
      record.tlSubOf = tlSubOf;
      record.tlTopCount = tlTopCount;
      record.w8OneGeom = geoms.size() == 1 ? 1u : 0u;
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
      record.w8OneGeom = 0;
      record.triV = 0;
      record.wide4 = wide4;
      record.wide4Tmap = 0;
#if BARNEY_W4A_QNODE
      record.wide4q = 0;
#endif
      record.tlSubOf = 0;
      record.tlTopCount = 0;
      return record;
    }

  }
}
