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
      for (int instID=0;instID<numInstances;instID++) {
        auto &inst = h_instances[instID];
        inst.group = ((GeomGroup*)groups[instID])->getRecord();
        inst.worldToObjectXfm = rcp(xfms[instID]);
        inst.objectToWorldXfm = xfms[instID];
        inst.ID = instanceIDs.empty()?instID:instanceIDs[instID];
      }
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

    TrianglesGeomGroup::~TrianglesGeomGroup()
    { freeClusterBLAS(); }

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
      buildConfig.maxAllowedLeafSize = 4;
      cuBQL::DeviceMemoryResource memResource;

      BARNEY_CUDA_SYNC_CHECK();

# if 0
      cuBQL::cuda::sahBuilder(bvh,
                              (const cuBQL::box_t<float,3>*)primBounds,
                              numPrims,
                              buildConfig,
                              device->stream,
                              memResource);
# else
      cuBQL::gpuBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)primBounds,
                        numPrims,
                        buildConfig,
                        device->stream,
                        memResource);
# endif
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
# if 0
      cuBQL::cuda::sahBuilder(bvh,
                        (const cuBQL::box_t<float,3>*)primBounds,
                        numPrims,
                        buildConfig,
                        device->stream,
                        memResource);
# else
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
    }
    
    UserGeomGroup::UserGeomGroup(Device *device,
                                 const std::vector<Geom *> &geoms)
      : GeomGroup(device, geoms)
    {}

    GeomGroup::DeviceRecord TrianglesGeomGroup::getRecord() 
    {
      DeviceRecord record;
      record.isTrianglesGroup = true;
      record.sbtEntrySize = sbtEntrySize;
      record.sbt = sbt;
      record.prims = prims;
      record.bvhNodes = bvhNodes;
      record.clusters = clusters;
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
      return record;
    }

  }
}
