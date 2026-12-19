// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "barney/native/MPIContext.h"
#include "barney/native/globalTrace/All2all.h"
#if BARNEY_HAVE_NCCL
# include <nccl.h>
# if NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
#  include <nccl_device/host.h>   // ncclGetPeerDevicePointer, ncclTeamLsa
#  define BARNEY_HAVE_NCCL_LSA 1
# endif
#endif
#include "barney/native/DeviceGroup.h"
#include "barney/native/render/RayQueue.h"
#include "barney/native/FromEnv.h"

namespace BARNEY_NS {
  namespace native {

#if RTC_DEVICE_CODE
    /* the exchange kernels touch a few fields of the 144-byte Ray; read
       and write them as 16-byte vectors (field-by-field 2/4-byte accesses
       at a 144-byte stride kept the LSU queue full, as the ray queues did
       before Ray.h's loadVec/storeVec). Bytes [0,80) hold org, dir, tMax
       (chunks 0-1), rngSeed, P, the normals (2-3) and the flag bits at
       64 (chunk 4, with the first bytes of hitBSDF). */
    static_assert(offsetof(Ray,rngSeed) == 32 && offsetof(Ray,P) == 40
                  && offsetof(Ray,hitBSDF) == 68 && sizeof(Ray) % 16 == 0,
                  "Ray layout");
    enum { RAY_HEAD = 5 };
    __rtc_device __forceinline__ void loadRayHead(const Ray *src, uint4 (&q)[RAY_HEAD])
    {
      const uint4 *s = (const uint4 *)__builtin_assume_aligned(src,16);
#pragma unroll
      for (int i = 0; i < RAY_HEAD; i++) q[i] = s[i];
    }
    template<typename T>
    __rtc_device __forceinline__ void storeAny(T *dst, const T &v)
    { if constexpr (sizeof(T) % 16 == 0) storeVec(dst,v); else *dst = v; }
    template<typename T>
    __rtc_device __forceinline__ T loadAny(const T *src)
    { if constexpr (sizeof(T) % 16 == 0) return loadVec(src); else return *src; }
#endif

    __rtc_global
    void createRayOnly(const rtc::ComputeInterface &ci,
                       RayOnly *rayOnly,
                       Ray *rayQueue,
                       int N)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= N) return;

      uint4 q[RAY_HEAD];
      loadRayHead(rayQueue+tid,q);
      Ray r;
      memcpy(&r,q,sizeof(q));
      RayOnly o = {};
      o.org = r.org;
      o.dir = r.dir;
      o.tMax = r.tMax;
      o.isInMedium = r.isInMedium;
      o.isShadowRay = r.isShadowRay;
      o.dbg = r._dbg;
      o.crosshair = r.crosshair;
      o.rngSeed = r.rngSeed;
      storeAny(rayOnly+tid,o);
#endif
    }

    __rtc_global
    void buildHitsOnly(const rtc::ComputeInterface &ci,
                       HitOnly *hitOnly,
                       Ray *rayQueue,
                       int N)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= N) return;

      const Ray r = loadVec(rayQueue+tid);
      HitOnly h = {};
      h.tHit = r.tMax;
      h.P = r.P;
      h.shadingNormal = r.shadingNormal;
      h.geometricNormal = r.geometricNormal;
      h.hitBSDF = r.hitBSDF;
      h.bsdfType = r.bsdfType;
      storeAny(hitOnly+tid,h);
#endif
    }


  
    /*! given the set of rays we've recevied across all the differnet
      peers, reformat them into the classical 'barney::render::Ray'
      format, and put them into the rayqueue that the tracekernel
      would expect */
    __rtc_global
    void buildStagedRayQueue(const rtc::ComputeInterface &ci,
                             Ray *rayQueue,
                             RayOnly *rayOnly,
                             int N)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= N) return;

      // read-modify-write of the 16-byte chunks that change (0, 1, 2
      // for rngSeed, 4 for the flags): P/normals, hitBSDF and the other
      // flag bits are kept
      const RayOnly o = loadAny(rayOnly+tid);
      uint4 q[RAY_HEAD];
      loadRayHead(rayQueue+tid,q);
      Ray r;
      memcpy(&r,q,sizeof(q));
      r.org = o.org;
      r.dir = o.dir;
      r.tMax = o.tMax;
      r.isInMedium = o.isInMedium;
      r.isShadowRay = o.isShadowRay;
      r._dbg = o.dbg;
      r.crosshair = o.crosshair;
      r.rngSeed = o.rngSeed;
      r.bsdfType = PackedBSDF::INVALID;
      memcpy(q,&r,sizeof(q));
      uint4 *d = (uint4 *)__builtin_assume_aligned(rayQueue+tid,16);
      d[0] = q[0]; d[1] = q[1]; d[2] = q[2]; d[4] = q[4];
#endif
    }
  
    __rtc_global
    void reduceReceivedHits(const rtc::ComputeInterface &ci,
                            Ray *rayQueueThisRank,
                            HitOnly *hitOnlyAllRanks,
                            int nRays,
                            int islandSize)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= nRays) return;

      Ray ray = loadVec(rayQueueThisRank+tid);
      bool changed = false;
      for (int peer=0;peer<islandSize;peer++) {
        const HitOnly *hitp = hitOnlyAllRanks+peer*nRays+tid;
        if (hitp->tHit >= ray.tMax) continue;
        const HitOnly hit = loadAny(hitp);
        ray.tMax     = hit.tHit;
        ray.bsdfType = hit.bsdfType;
        ray.hitBSDF  = hit.hitBSDF;
        ray.P        = hit.P;
        ray.shadingNormal = hit.shadingNormal;
        ray.geometricNormal = hit.geometricNormal;
        changed = true;
      }
      // a ray no peer hit closer is unchanged: no write-back
      if (changed) storeVec(rayQueueThisRank+tid,ray);
#endif
    }


#if BARNEY_HAVE_NCCL
# define BN_NCCL_CALL(call)                                             \
    { ncclResult_t r_ = call;                                           \
      if (r_ != ncclSuccess)                                            \
        throw std::runtime_error(std::string("NCCL error: ")            \
                                 + ncclGetErrorString(r_)); }
#endif

    /* all2all:direct kernels. Remote (NVLink) stores must be coalesced:
       a warp writing 32 scattered 16-byte pieces sends 32 small
       transactions (first version: 2 / 4 ranks 7.97 / 12.06 ms vs 6.10 /
       6.51 with MPI). So each block streams its records as consecutive
       16-byte words: consecutive rays have consecutive destinations. */
    enum { DIRECT_RAYS_PER_BLOCK = 128 };

    /*! rays: block (peer, b) packs local rays [b*128, b*128+128) as
        32-byte RayOnly records (as createRayOnly) in shared memory and
        streams them into peer's ray receive buffer at this rank's slot;
        the peer stages them locally (buildStagedRayQueue). Whole 144-byte
        rays written straight into the staged queues were 4.5x the bytes
        (4 ranks: 7.28 vs 6.51 ms) */
    __rtc_global
    void k_pushRaysDirect(const rtc::ComputeInterface &ci,
                          DirectPeerPtrs P, Ray *rays, int n)
    {
#if RTC_DEVICE_CODE
      static_assert(sizeof(RayOnly) % 8 == 0, "RayOnly: 8-byte words");
      constexpr int W = sizeof(RayOnly)/8;    // 8-byte words per ray
      __shared__ RayOnly sh[DIRECT_RAYS_PER_BLOCK];
      const int nb   = (n + DIRECT_RAYS_PER_BLOCK-1)/DIRECT_RAYS_PER_BLOCK;
      const int peer = blockIdx.x / nb, b = blockIdx.x - peer*nb;
      const int i0   = b*DIRECT_RAYS_PER_BLOCK;
      const int nr   = min(DIRECT_RAYS_PER_BLOCK,n-i0);
      for (int k = threadIdx.x; k < nr; k += blockDim.x) {
        uint4 q[RAY_HEAD];
        loadRayHead(rays+i0+k,q);
        Ray r;
        memcpy(&r,q,sizeof(q));
        RayOnly o = {};
        o.org = r.org;
        o.dir = r.dir;
        o.tMax = r.tMax;
        o.isInMedium = r.isInMedium;
        o.isShadowRay = r.isShadowRay;
        o.dbg = r._dbg;
        o.crosshair = r.crosshair;
        o.rngSeed = r.rngSeed;
        sh[k] = o;
      }
      __syncthreads();
      uint2 *dst = (uint2 *)(P.rays[peer] + P.prefix[P.myRank] + i0);
      for (int c = threadIdx.x; c < nr*W; c += blockDim.x)
        dst[c] = ((const uint2 *)sh)[c];
#endif
    }

    /* hits, in two steps. Every rank's staged queue holds the same rays
       in the same order (all ranks' rays in rank order), so staged index
       j is the same ray everywhere. (1) each rank writes the hit
       distance of every staged ray into every peer's table, row = its
       rank; (2) the rank holding the closest hit (lowest rank on ties,
       as reduceReceivedHits) writes the full 112-byte hit into the
       owner's buffer, one slot per ray. Versus every rank returning a
       full hit for every ray: hit traffic 4 B x ranks + one 112-B record
       per hit ray, instead of 112 B x ranks. */
    __rtc_global
    void k_pushTHitsDirect(const rtc::ComputeInterface &ci,
                           DirectPeerPtrs P, Ray *staged, int M)
    {
#if RTC_DEVICE_CODE
      const int j = blockIdx.x*blockDim.x + threadIdx.x;
      if (j >= M) return;
      const float t = staged[j].tMax;
      for (int p = 0; p < P.nPeers; p++)
        P.tTable[p][P.myRank*M + j] = t;
#endif
    }

    /*! winner of staged ray j: lowest rank with the smallest distance,
        if that distance beats the ray's original tMax; -1 if no hit */
    __device__ __forceinline__
    int directWinner(const float *table, int nPeers, int M, int j,
                     float tOrig, float &tMin)
    {
      int w = -1;
      tMin = tOrig;
      for (int r = 0; r < nPeers; r++) {
        const float t = table[r*M + j];
        if (t < tMin) { tMin = t; w = r; }
      }
      return w;
    }

    __rtc_global
    void k_pushWinnerHitsDirect(const rtc::ComputeInterface &ci,
                                DirectPeerPtrs P, Ray *staged,
                                const RayOnly *rays, int M)
    {
#if RTC_DEVICE_CODE
      constexpr int W = sizeof(HitOnly)/16;   // 7 words per hit
      __shared__ HitOnly sh[DIRECT_RAYS_PER_BLOCK];
      __shared__ HitOnly *dst[DIRECT_RAYS_PER_BLOCK];
      const float *table = P.tTable[P.myRank];
      const int j0 = blockIdx.x*DIRECT_RAYS_PER_BLOCK;
      const int nr = min(DIRECT_RAYS_PER_BLOCK,M-j0);
      for (int k = threadIdx.x; k < nr; k += blockDim.x) {
        const int j = j0 + k;
        float tMin;
        dst[k] = 0;
        if (directWinner(table,P.nPeers,M,j,rays[j].tMax,tMin) != P.myRank)
          continue;
        int s = 0;
        while (s+1 < P.nPeers && j >= P.prefix[s+1]) s++;
        const Ray r = loadVec(staged+j);
        HitOnly h = {};
        h.tHit = r.tMax;
        h.P = r.P;
        h.shadingNormal = r.shadingNormal;
        h.geometricNormal = r.geometricNormal;
        h.hitBSDF = r.hitBSDF;
        h.bsdfType = r.bsdfType;
        sh[k] = h;
        dst[k] = P.hits[s] + (j - P.prefix[s]);
      }
      __syncthreads();
      for (int c = threadIdx.x; c < nr*W; c += blockDim.x) {
        const int k = c / W, w = c - k*W;
        if (dst[k]) ((uint4 *)dst[k])[w] = ((const uint4 *)&sh[k])[w];
      }
#endif
    }

    /*! owner: ray i of this rank (staged index prefix[me]+i) takes the
        winner's hit from slot i, if any rank hit closer than its tMax */
    __rtc_global
    void k_reduceWinnerHits(const rtc::ComputeInterface &ci,
                            DirectPeerPtrs P, Ray *rayQueue,
                            const HitOnly *hits, int nRays, int M)
    {
#if RTC_DEVICE_CODE
      const int i = blockIdx.x*blockDim.x + threadIdx.x;
      if (i >= nRays) return;
      Ray ray = loadVec(rayQueue+i);
      float tMin;
      if (directWinner(P.tTable[P.myRank],P.nPeers,M,P.prefix[P.myRank]+i,
                       ray.tMax,tMin) < 0) return;
      const HitOnly hit = loadVec(hits+i);
      ray.tMax     = hit.tHit;
      ray.bsdfType = hit.bsdfType;
      ray.hitBSDF  = hit.hitBSDF;
      ray.P        = hit.P;
      ray.shadingNormal = hit.shadingNormal;
      ray.geometricNormal = hit.geometricNormal;
      storeVec(rayQueue+i,ray);
#endif
    }

    /*! reset hit IDs to 'no hit yet', so the trace kernel's
        closest-depth test works on a freshly staged ray queue */
    __rtc_global
    void initHitIDs(const rtc::ComputeInterface &ci,
                    HitIDs *hitIDs,
                    int N)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= N) return;
      hitIDs[tid] = {BARNEY_INF,-1,-1,-1};
#endif
    }

    /*! given 'numSets' consecutive sets of 'nRays' hit IDs each
        (one set per peer that traced the same rays), write the
        closest one (by ID-pass depth) into 'out'. 'out' may be the
        same as 'in' (ie, first set) */
    __rtc_global
    void reduceHitIDs(const rtc::ComputeInterface &ci,
                      HitIDs *out,
                      const HitIDs *in,
                      int nRays,
                      int numSets)
    {
#if RTC_DEVICE_CODE
      int tid = ci.getLaunchIndex().x;
      if (tid >= nRays) return;

      HitIDs closest = in[tid];
      for (int set=1;set<numSets;set++) {
        const HitIDs &cand = in[set*nRays+tid];
        if (cand.depth < closest.depth)
          closest = cand;
      }
      out[tid] = closest;
#endif
    }

    MPIAll2all::MPIAll2all(MPIContext *context)
      : GlobalTraceImpl(context),
        context(context)
    {
      opt_mpi = FromEnv::enabled("opt_mpi");
      if (opt_mpi && context->devices.size() > 1)
        throw std::runtime_error("opt_mpi_all2all optimization only works for exactly one gpu per rank, and without island parallelism");
      if (opt_mpi)
        std::cout << "trying to optimize mpi-calls in all2all method" <<std::endl;
      perLogical.resize(context->devices.size());

      useLsa = FromEnv::enabled("lsa");
      useDirect = FromEnv::enabled("direct") || useLsa;
      if (useDirect) {
        if ((int)context->devices.size() != 1
            || context->topo->islandSize() != context->world.size
            || context->world.size > DirectPeerPtrs::MAX)
          throw std::runtime_error("all2all:direct needs one GPU per rank, one island over all ranks, at most 8 ranks");
        if (context->world.rank == 0 && !useLsa)
          std::cout << "#barney: all2all with direct NVLink writes (CUDA IPC)" << std::endl;
      }
      useNccl = FromEnv::enabled("nccl");
      if (useNccl || useLsa) {
#if BARNEY_HAVE_NCCL
        auto &world = context->world;
        if ((int)context->devices.size() != 1
            || context->topo->islandSize() != world.size)
          throw std::runtime_error("all2all:nccl needs one GPU per rank and one island over all ranks");
        ncclUniqueId id;
        if (world.rank == 0) BN_NCCL_CALL(ncclGetUniqueId(&id));
        BN_MPI_CALL(Bcast(&id,sizeof(id),MPI_BYTE,0,world.comm));
        auto device = context->devices[0];
        SetActiveGPU forDuration(device);
        BN_NCCL_CALL(ncclCommInitRank(&ncclComm,world.size,id,world.rank));
        if (useLsa) {
#if BARNEY_HAVE_NCCL_LSA
          // every rank must be load/store reachable (one NVLink domain)
          int ok = ncclTeamLsa(ncclComm).nRanks == world.size, allOk = 0;
          BN_MPI_CALL(Allreduce(&ok,&allOk,1,MPI_INT,MPI_MIN,world.comm));
          if (!allOk)
            throw std::runtime_error("all2all:lsa: not all ranks share one NVLink domain");
#else
          throw std::runtime_error("all2all:lsa needs NCCL >= 2.28 (symmetric windows)");
#endif
        }
        context->ncclComm = ncclComm;
        if (world.rank == 0)
          std::cout << (useLsa
                        ? "#barney: all2all over NCCL symmetric windows (direct NVLink stores)"
                        : "#barney: all2all ray/hit exchange over NCCL") << std::endl;
#else
        throw std::runtime_error("BARNEY_CONFIG=nccl, but barney was built without NCCL (BARNEY_NCCL)");
#endif
      }

      auto topo = context->topo;
      int islandSize = context->topo->islandSize();
      for (auto device : context->devices) {
        auto pld = getPLD(device);
        int myGID = device->globalRank();
        auto &ourDev  = topo->allDevices[myGID];
        pld->perIslandPeer.rayCount.resize(islandSize);
      }
    }
  
    MPIAll2all::PLD *MPIAll2all::getPLD(Device *device)
    {
      assert(device);
      assert(device->deviceIdx >= 0);
      assert(device->deviceIdx < perLogical.size());
      return &perLogical[device->deviceIdx];
    }

    void MPIAll2all::ensureAllOurQueuesAreLargeEnough()
    {
      for (auto device : context->devices) {
        auto rtc = device->rtc;
        PLD *pld = getPLD(device);
        size_t ourRequiredQueueSize
          = device->rayQueue->size * context->topo->islandSize();
        if (useDirect) {
          // peers write into each other's buffers: resize all together
          unsigned long long req = ourRequiredQueueSize, maxReq = 0;
          BN_MPI_CALL(Allreduce(&req,&maxReq,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,
                                context->world.comm));
          ourRequiredQueueSize = maxReq;
        }
        if (ourRequiredQueueSize > pld->currentSize) {
          std::cout << "resizing ray queues from " << pld->currentSize << " to " << ourRequiredQueueSize << std::endl;
          if (pld->send.raysOnly) rtc->freeMem(pld->send.raysOnly);
          if (pld->send.hitsOnly) rtc->freeMem(pld->send.hitsOnly);
          if (pld->stagedRayQueue) rtc->freeMem(pld->stagedRayQueue);
          if (pld->send.hitIDs) rtc->freeMem(pld->send.hitIDs);
          if (pld->recv.hitIDs) rtc->freeMem(pld->recv.hitIDs);
          if (useLsa) {
#if BARNEY_HAVE_NCCL_LSA
            if (pld->lsaWin) {
              BN_NCCL_CALL(ncclCommWindowDeregister(ncclComm,pld->lsaWin));
              BN_NCCL_CALL(ncclMemFree(pld->lsaBuf));
              pld->lsaWin = 0; pld->lsaBuf = 0;
            }
#endif
          } else {
            if (pld->recv.raysOnly) rtc->freeMem(pld->recv.raysOnly);
            if (pld->recv.hitsOnly) rtc->freeMem(pld->recv.hitsOnly);
            if (pld->tTable) rtc->freeMem(pld->tTable);
          }
        
          size_t N = ourRequiredQueueSize;
          pld->send.raysOnly = (RayOnly*)rtc->allocMem(N*sizeof(RayOnly));
          pld->send.hitsOnly = (HitOnly*)rtc->allocMem(N*sizeof(HitOnly));
          pld->stagedRayQueue = (Ray *)rtc->allocMem(N*sizeof(Ray));
          /* hit IDs: ours for the rays we trace, theirs for ours
             (recv holds one set per island peer) */
          pld->send.hitIDs = (HitIDs*)rtc->allocMem(N*sizeof(HitIDs));
          pld->recv.hitIDs = (HitIDs*)rtc->allocMem(N*sizeof(HitIDs));
          if (useLsa) {
#if BARNEY_HAVE_NCCL_LSA
            // one symmetric window: [rays | hits | distance table]
            auto align = [](size_t b) { return (b + 4095) & ~(size_t)4095; };
            const size_t bRays = align(N*sizeof(RayOnly)), bHits = align(N*sizeof(HitOnly));
            const size_t bTab  = align(N*context->topo->islandSize()*sizeof(float));
            SetActiveGPU forDuration(device);
            BN_NCCL_CALL(ncclMemAlloc(&pld->lsaBuf,bRays+bHits+bTab));
            BN_NCCL_CALL(ncclCommWindowRegister(ncclComm,pld->lsaBuf,bRays+bHits+bTab,
                                                &pld->lsaWin,NCCL_WIN_COLL_SYMMETRIC));
            char *b = (char *)pld->lsaBuf;
            pld->recv.raysOnly = (RayOnly *)b;
            pld->recv.hitsOnly = (HitOnly *)(b + bRays);
            pld->tTable        = (float *)(b + bRays + bHits);
#endif
          } else {
            pld->recv.raysOnly = (RayOnly*)rtc->allocMem(N*sizeof(RayOnly));
            pld->recv.hitsOnly = (HitOnly*)rtc->allocMem(N*sizeof(HitOnly));
            if (useDirect)
              pld->tTable = (float *)rtc->allocMem(N*context->topo->islandSize()*sizeof(float));
          }
        
          pld->currentSize = N;
          if (useDirect) exchangeDirectHandles();
        }
      }
    }

    // step 1: have all ranks exchange which (global) device has how
    // many rays (needed to set up the send/receives)
    void MPIAll2all::exchangeHowManyRaysEachDeviceHas()
    {
      auto &world = context->world;
      auto topo = context->topo;

      if (opt_mpi || useNccl || useDirect) {
        auto device = context->devices[0];
        auto pld = getPLD(device);
        const int &myRayCount = device->rayQueue->numActive;
        BN_MPI_CALL(Allgather(&myRayCount,1,MPI_INT,
                              (int*)pld->perIslandPeer.rayCount.data(),
                              1,MPI_INT,
                              world.comm));
      } else {
        int islandSize = context->topo->islandSize();
        std::vector<MPI_Request> requests;
        for (auto device : context->devices) {
          auto pld = getPLD(device);
          int myGID = device->globalRank();
          auto &ourDev  = topo->allDevices[myGID];
          // pld->perIslandPeer.rayCount.resize(islandSize);

          /* iw: use reference here, to make sure the send doesn't use a stack temp */
          int &myRayCount = device->rayQueue->numActive;
          const std::vector<int> &peers
            = topo->islands[topo->islandOf[device->globalRank()]];
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            // world.send(peerDev.worldRank,peerDev.local,&myRayCount,1,req);
            // requests.push_back(req);
            world.recv(peerDev.worldRank,(ourDev.local << 8) + peerDev.local,
                       &pld->perIslandPeer.rayCount[topo->islandRankOf[peer]],1,req);
            requests.push_back(req);
          }
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            world.send(peerDev.worldRank,(peerDev.local << 8) + ourDev.local,
                       &myRayCount,1,req);
            requests.push_back(req);
            // world.recv(peerDev.worldRank,peerDev.local,
            //            &pld->perIslandPeer.rayCount[topo->islandRankOf[peer]],1,req);
            // requests.push_back(req);
          }
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        requests.clear();
      }
    }

  
    void MPIAll2all::traceAllReceivedRays(const std::vector<World *> &worlds,
                                          uint32_t rngSeed,
                                          bool needHitIDs)
    {
      auto topo = context->topo;

      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        __rtc_launch(device->rtc,
                     buildStagedRayQueue,
                     divRoundUp(pld->numRemoteRaysReceived,1024),1024,
                     // args
                     pld->stagedRayQueue,
                     pld->recv.raysOnly,
                     pld->numRemoteRaysReceived);
        if (needHitIDs)
          __rtc_launch(device->rtc,
                       initHitIDs,
                       divRoundUp(pld->numRemoteRaysReceived,1024),1024,
                       // args
                       pld->send.hitIDs,
                       pld->numRemoteRaysReceived);
      }
    
      for (auto device : context->devices) {
        PLD *pld = getPLD(device);
      
        device->rtc->sync();
        // receiveAndShadeWriteQueue
        pld->savedOriginalRayCount = device->rayQueue->numActive;
        pld->savedOriginalRayQueue = device->rayQueue->traceAndShadeReadQueue.rays;
        pld->savedOriginalHitIDs = device->rayQueue->traceAndShadeReadQueue.hitIDs;
        device->rayQueue->traceAndShadeReadQueue.rays = pld->stagedRayQueue;
        /* have trace write hit IDs straight into the buffer we'll
           send back to the rays' owners */
        device->rayQueue->traceAndShadeReadQueue.hitIDs = pld->send.hitIDs;
        device->rayQueue->numActive = pld->numRemoteRaysReceived;
      }

      context->traceRaysLocally(worlds,rngSeed,needHitIDs);
    }
  

    void MPIAll2all::sendAndReceiveRays()
    {
      auto topo = context->topo;
      auto &world = context->world;

      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        int numRays = device->rayQueue->numActive;
        int bs = 128;
        int nb = divRoundUp(numRays,bs);
        __rtc_launch(device->rtc,
                     createRayOnly,
                     nb,bs,
                     // args
                     pld->send.raysOnly,
                     device->rayQueue->traceAndShadeReadQueue.rays,
                     numRays);
      }

#if BARNEY_HAVE_NCCL
      if (useNccl) {
        // stream-ordered behind createRayOnly: no host sync
        auto device = context->devices[0];
        SetActiveGPU forDuration(device);
        auto pld = getPLD(device);
        const int myRayCount = device->rayQueue->numActive;
        int recvOfs = 0;
        BN_NCCL_CALL(ncclGroupStart());
        for (int peer = 0; peer < world.size; peer++) {
          const int recvCount = pld->perIslandPeer.rayCount[peer];
          if (myRayCount)
            BN_NCCL_CALL(ncclSend(pld->send.raysOnly,myRayCount*sizeof(RayOnly),
                                  ncclUint8,peer,ncclComm,device->rtc->stream));
          if (recvCount)
            BN_NCCL_CALL(ncclRecv(pld->recv.raysOnly+recvOfs,recvCount*sizeof(RayOnly),
                                  ncclUint8,peer,ncclComm,device->rtc->stream));
          recvOfs += recvCount;
        }
        BN_NCCL_CALL(ncclGroupEnd());
        pld->numRemoteRaysReceived = recvOfs;
        return;
      }
#endif
      if (opt_mpi) {
        std::vector<int> recvOffsets(world.size);
        std::vector<int> recvCounts(world.size);

        auto device = context->devices[0];
        device->rtc->sync();
        auto pld = getPLD(device);
      
        int myGID = device->globalRank();
        auto &ourDev  = topo->allDevices[myGID];
        
        pld->numRemoteRaysReceived = 0;      
        int myRayCount = device->rayQueue->numActive;
        // have ray count, can compute send buf and send count:
        const void *sendBuf = pld->send.raysOnly;
        int sendCount = myRayCount * sizeof(RayOnly);
        void *recvBuf = pld->recv.raysOnly;
        int recvOfs = 0;
        for (int peer=0;peer<world.size;peer++) {
          int recvCount = pld->perIslandPeer.rayCount[peer];
          recvOffsets[peer] = recvOfs*sizeof(RayOnly); // BYTES!
          recvCounts[peer] = recvCount*sizeof(RayOnly); // BYTES!
          recvOfs += recvCount; // RAYS
        }
        pld->numRemoteRaysReceived = recvOfs;
        BN_MPI_CALL(Allgatherv(sendBuf,sendCount,
                               MPI_BYTE,
                               recvBuf,(int*)recvCounts.data(),(int*)recvOffsets.data(),
                               MPI_BYTE,
                               world.comm));
      } else {
        std::vector<MPI_Request> requests;
        for (auto device : context->devices) {
          device->rtc->sync();
          auto pld = getPLD(device);
          int myGID = device->globalRank();
          auto &ourDev  = topo->allDevices[myGID];
        
          pld->numRemoteRaysReceived = 0;      
          int myRayCount = device->rayQueue->numActive;
          const std::vector<int> &peers
            = topo->islands[topo->islandOf[device->globalRank()]];
          int recvOfs = 0;
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            int peerIslandRank = topo->islandRankOf[peer];
            int recvCount = pld->perIslandPeer.rayCount[peerIslandRank];
            if (peer == device->_globalRank) {
              if (recvCount > 0) {
                device->rtc->copyAsync(pld->recv.raysOnly+recvOfs,
                                       pld->send.raysOnly,
                                       recvCount*sizeof(RayOnly));
              }
            } else {
              if (recvCount) {
                MPI_Request req;
                world.recv(peerDev.worldRank,(ourDev.local << 8) + peerDev.local,
                           pld->recv.raysOnly+recvOfs,recvCount,req);
                requests.push_back(req);
              }
            }
            recvOfs += recvCount;
          }
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            int peerIslandRank = topo->islandRankOf[peer];
            int recvCount = pld->perIslandPeer.rayCount[peerIslandRank];
          
            if (peer == device->_globalRank) {
              // this was a memcpy, nothing to do
            } else {
              if (myRayCount) {
                world.send(peerDev.worldRank,(peerDev.local << 8) + ourDev.local,
                           pld->send.raysOnly,myRayCount,req);
                requests.push_back(req);
              }
            }
          }
          pld->numRemoteRaysReceived = recvOfs;
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
      }
    }
  
    void MPIAll2all::sendAndReceiveHits(bool needHitIDs)
    {
      auto &world = context->world;
      auto topo = context->topo;

      for (auto device : context->devices) {
        device->rtc->sync();
        auto pld = getPLD(device);
        __rtc_launch(device->rtc,
                     buildHitsOnly,
                     divRoundUp(pld->numRemoteRaysReceived,1024),1024,
                     // args
                     pld->send.hitsOnly,
                     device->rayQueue->traceAndShadeReadQueue.rays,
                     pld->numRemoteRaysReceived);
      }

#if BARNEY_HAVE_NCCL
      if (useNccl) {
        // stream-ordered behind buildHitsOnly: hits of the rays peer p
        // sent go back to p; ours come back from every peer
        auto device = context->devices[0];
        SetActiveGPU forDuration(device);
        auto pld = getPLD(device);
        const int myRayCount = pld->savedOriginalRayCount;
        int sendOfs = 0, recvOfs = 0;
        BN_NCCL_CALL(ncclGroupStart());
        for (int peer = 0; peer < world.size; peer++) {
          const int sendCount = pld->perIslandPeer.rayCount[peer];
          if (sendCount)
            BN_NCCL_CALL(ncclSend(pld->send.hitsOnly+sendOfs,sendCount*sizeof(HitOnly),
                                  ncclUint8,peer,ncclComm,device->rtc->stream));
          if (myRayCount)
            BN_NCCL_CALL(ncclRecv(pld->recv.hitsOnly+recvOfs,myRayCount*sizeof(HitOnly),
                                  ncclUint8,peer,ncclComm,device->rtc->stream));
          sendOfs += sendCount;
          recvOfs += myRayCount;
        }
        BN_NCCL_CALL(ncclGroupEnd());
        return;
      }
#endif
      if (opt_mpi) {
        auto device = context->devices[0];
        device->rtc->sync();
        auto pld = getPLD(device);
        int myGID = device->globalRank();
        int myRayCount = pld->savedOriginalRayCount;
        int sendOfs = 0;
        int recvOfs = 0;
        void *recvBuf = pld->recv.hitsOnly;
        void *sendBuf = pld->send.hitsOnly;
        std::vector<int> recvOffsets(world.size);
        std::vector<int> recvCounts(world.size);
        std::vector<int> sendOffsets(world.size);
        std::vector<int> sendCounts(world.size);
        for (int peer=0;peer<world.size;peer++) {
          int sendCount = pld->perIslandPeer.rayCount[peer];
          int recvCount = myRayCount;
          sendOffsets[peer] = sendOfs * sizeof(HitOnly);
          recvOffsets[peer] = recvOfs * sizeof(HitOnly);
          // if (peer == device->globalRank()) {
          //   if (recvCount > 0)
          //     device->rtc->copyAsync(pld->recv.hitsOnly+recvOfs,
          //                            pld->send.hitsOnly+sendOfs,
          //                            recvCount*sizeof(HitOnly));
          //   sendCounts[peer] = 0;
          //   recvCounts[peer] = 0;
          // } else {
          sendCounts[peer] = sendCount * sizeof(HitOnly);
          recvCounts[peer] = recvCount * sizeof(HitOnly);
          recvOfs += recvCount;
          sendOfs += sendCount;
          // }
        }
        BN_MPI_CALL(Alltoallv(sendBuf,
                              (const int*)sendCounts.data(),
                              (const int*)sendOffsets.data(),
                              MPI_BYTE,
                              recvBuf,
                              (const int*)recvCounts.data(),
                              (const int*)recvOffsets.data(),
                              MPI_BYTE,
                              world.comm));
      } else {
        std::vector<MPI_Request> requests;
        for (auto device : context->devices) {
          device->rtc->sync();
          auto pld = getPLD(device);
          int myGID = device->globalRank();
          auto &ourDev  = topo->allDevices[myGID];

          int myRayCount = pld->savedOriginalRayCount;
          const std::vector<int> &peers
            = topo->islands[topo->islandOf[device->globalRank()]];
          int sendOfs = 0;
          int recvOfs = 0;
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            int peerIslandRank = topo->islandRankOf[peer];
            int sendCount = pld->perIslandPeer.rayCount[peerIslandRank];
            int recvCount = myRayCount;
            if (peer == device->globalRank()) {
              if (recvCount > 0)
                device->rtc->copyAsync(pld->recv.hitsOnly+recvOfs,
                                       pld->send.hitsOnly+sendOfs,
                                       recvCount*sizeof(HitOnly));
            } else {
              world.recv(peerDev.worldRank,(ourDev.local << 8)+peerDev.local,
                         pld->recv.hitsOnly+recvOfs,recvCount,req);
              requests.push_back(req);
            }
            recvOfs += recvCount;
            sendOfs += sendCount;
          }
          sendOfs = 0;
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            int peerIslandRank = topo->islandRankOf[peer];
            int sendCount = pld->perIslandPeer.rayCount[peerIslandRank];
            if (peer == device->globalRank()) {
            } else {
              world.send(peerDev.worldRank,(peerDev.local << 8)+ourDev.local,
                         pld->send.hitsOnly+sendOfs,sendCount,req);
              requests.push_back(req);
            }
            sendOfs += sendCount;
          }
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        requests.clear();
      }
    }

    template<typename T>
    void MPIAll2all::exchangeHitData(T *PLD::Buffers::*buffer)
    {
      auto &world = context->world;
      auto topo = context->topo;

      if (opt_mpi) {
        auto device = context->devices[0];
        device->rtc->sync();
        auto pld = getPLD(device);
        int myGID = device->globalRank();
        int myRayCount = pld->savedOriginalRayCount;
        int sendOfs = 0;
        int recvOfs = 0;
        void *recvBuf = (pld->recv.*buffer);
        void *sendBuf = (pld->send.*buffer);
        std::vector<int> recvOffsets(world.size);
        std::vector<int> recvCounts(world.size);
        std::vector<int> sendOffsets(world.size);
        std::vector<int> sendCounts(world.size);
        for (int peer=0;peer<world.size;peer++) {
          int sendCount = pld->perIslandPeer.rayCount[peer];
          int recvCount = myRayCount;
          sendOffsets[peer] = sendOfs * sizeof(T);
          recvOffsets[peer] = recvOfs * sizeof(T);
          // if (peer == device->globalRank()) {
          //   if (recvCount > 0)
          //     device->rtc->copyAsync((pld->recv.*buffer)+recvOfs,
          //                            (pld->send.*buffer)+sendOfs,
          //                            recvCount*sizeof(T));
          //   sendCounts[peer] = 0;
          //   recvCounts[peer] = 0;
          // } else {
          sendCounts[peer] = sendCount * sizeof(T);
          recvCounts[peer] = recvCount * sizeof(T);
          recvOfs += recvCount;
          sendOfs += sendCount;
          // }
        }
        BN_MPI_CALL(Alltoallv(sendBuf,
                              (const int*)sendCounts.data(),
                              (const int*)sendOffsets.data(),
                              MPI_BYTE,
                              recvBuf,
                              (const int*)recvCounts.data(),
                              (const int*)recvOffsets.data(),
                              MPI_BYTE,
                              world.comm));
      } else {
        std::vector<MPI_Request> requests;
        for (auto device : context->devices) {
          device->rtc->sync();
          auto pld = getPLD(device);
          int myGID = device->globalRank();
          auto &ourDev  = topo->allDevices[myGID];

          int myRayCount = pld->savedOriginalRayCount;
          const std::vector<int> &peers
            = topo->islands[topo->islandOf[device->globalRank()]];
          int sendOfs = 0;
          int recvOfs = 0;
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            int peerIslandRank = topo->islandRankOf[peer];
            int sendCount = pld->perIslandPeer.rayCount[peerIslandRank];
            int recvCount = myRayCount;
            if (peer == device->globalRank()) {
              if (recvCount > 0)
                device->rtc->copyAsync((pld->recv.*buffer)+recvOfs,
                                       (pld->send.*buffer)+sendOfs,
                                       recvCount*sizeof(T));
            } else {
              world.recv(peerDev.worldRank,(ourDev.local << 8)+peerDev.local,
                         (pld->recv.*buffer)+recvOfs,recvCount,req);
              requests.push_back(req);
            }
            recvOfs += recvCount;
            sendOfs += sendCount;
          }
          sendOfs = 0;
          for (auto peer : peers) {
            auto &peerDev = topo->allDevices[peer];
            MPI_Request req;
            int peerIslandRank = topo->islandRankOf[peer];
            int sendCount = pld->perIslandPeer.rayCount[peerIslandRank];
            if (peer == device->globalRank()) {
            } else {
              world.send(peerDev.worldRank,(peerDev.local << 8)+ourDev.local,
                         (pld->send.*buffer)+sendOfs,sendCount,req);
              requests.push_back(req);
            }
            sendOfs += sendCount;
          }
        }
        BN_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));
        requests.clear();
      }
    }

    // step 5: merge all the received hits back with the rays that
    // spawend them, and write them into local ray queue.
    void MPIAll2all::mergeReceivedHitsWithOriginalRays(bool needHitIDs)
    {
      if (useDirect) {
        auto device = context->devices[0];
        PLD *pld = getPLD(device);
        const int myRayCount = pld->savedOriginalRayCount;
        __rtc_launch(device->rtc,k_reduceWinnerHits,
                     divRoundUp(myRayCount,128),128,
                     direct,pld->savedOriginalRayQueue,pld->recv.hitsOnly,
                     myRayCount,pld->numRemoteRaysReceived);
        if (needHitIDs)
          __rtc_launch(device->rtc,
                       reduceHitIDs,
                       divRoundUp(myRayCount,128),128,
                       pld->savedOriginalHitIDs,
                       (const HitIDs *)pld->recv.hitIDs,
                       myRayCount,
                       context->topo->islandSize());
        device->rayQueue->numActive = myRayCount;
        device->rayQueue->traceAndShadeReadQueue.rays = pld->savedOriginalRayQueue;
        device->rayQueue->traceAndShadeReadQueue.hitIDs = pld->savedOriginalHitIDs;
        device->rtc->sync();
        return;
      }
      // auto &world = context->world;
      auto topo = context->topo;
      int islandSize = context->topo->islandSize();

      for (auto device : context->devices) {
        SetActiveGPU forDuration(device);
        PLD *pld = getPLD(device);
        int myRayCount = pld->savedOriginalRayCount;
        __rtc_launch(device->rtc,
                     reduceReceivedHits,
                     divRoundUp(myRayCount,128),128,
                     // args
                     pld->savedOriginalRayQueue,
                     pld->recv.hitsOnly,
                     myRayCount,
                     islandSize);
        if (needHitIDs)
          __rtc_launch(device->rtc,
                       reduceHitIDs,
                       divRoundUp(myRayCount,128),128,
                       // args
                       pld->savedOriginalHitIDs,
                       (const HitIDs *)pld->recv.hitIDs,
                       myRayCount,
                       islandSize);
        device->rayQueue->numActive = myRayCount;
        device->rayQueue->traceAndShadeReadQueue.rays = pld->savedOriginalRayQueue;
        device->rayQueue->traceAndShadeReadQueue.hitIDs = pld->savedOriginalHitIDs;
      }

      for (auto device : context->devices)
        device->rtc->sync();
    }

  
    void MPIAll2all::exchangeDirectHandles()
    {
      auto &world = context->world;
      auto device = context->devices[0];
      SetActiveGPU forDuration(device);
      PLD *pld = getPLD(device);
      if (useLsa) {
#if BARNEY_HAVE_NCCL_LSA
        // peers' copies of the window, at the same offsets as ours
        const size_t oHits = (char *)pld->recv.hitsOnly - (char *)pld->lsaBuf;
        const size_t oTab  = (char *)pld->tTable - (char *)pld->lsaBuf;
        direct.nPeers = world.size;
        direct.myRank = world.rank;
        for (int p = 0; p < world.size; p++) {
          void *r = 0, *h = 0, *tt = 0;
          BN_NCCL_CALL(ncclGetPeerDevicePointer(pld->lsaWin,0,p,&r));
          BN_NCCL_CALL(ncclGetPeerDevicePointer(pld->lsaWin,oHits,p,&h));
          BN_NCCL_CALL(ncclGetPeerDevicePointer(pld->lsaWin,oTab,p,&tt));
          if (!r || !h || !tt)
            throw std::runtime_error("all2all:lsa: no load/store pointer for a peer");
          direct.rays[p]   = (RayOnly *)r;
          direct.hits[p]   = (HitOnly *)h;
          direct.tTable[p] = (float *)tt;
        }
        BN_MPI_CALL(Barrier(world.comm));
        return;
#endif
      }
      for (int p = 0; p < direct.nPeers; p++)
        if (p != direct.myRank && direct.rays[p]) {
          cudaIpcCloseMemHandle(direct.rays[p]);
          cudaIpcCloseMemHandle(direct.hits[p]);
          cudaIpcCloseMemHandle(direct.tTable[p]);
        }
      cudaIpcMemHandle_t mine[3];
      if (cudaIpcGetMemHandle(&mine[0],pld->recv.raysOnly) != cudaSuccess
          || cudaIpcGetMemHandle(&mine[1],pld->recv.hitsOnly) != cudaSuccess
          || cudaIpcGetMemHandle(&mine[2],pld->tTable) != cudaSuccess)
        throw std::runtime_error("all2all:direct: cudaIpcGetMemHandle failed");
      std::vector<cudaIpcMemHandle_t> all(3*world.size);
      BN_MPI_CALL(Allgather(mine,(int)sizeof(mine),MPI_BYTE,
                            all.data(),(int)sizeof(mine),MPI_BYTE,world.comm));
      direct.nPeers = world.size;
      direct.myRank = world.rank;
      for (int p = 0; p < world.size; p++) {
        if (p == world.rank) {
          direct.rays[p] = pld->recv.raysOnly;
          direct.hits[p] = pld->recv.hitsOnly;
          direct.tTable[p] = pld->tTable;
          continue;
        }
        void *s = 0, *h = 0, *tt = 0;
        if (cudaIpcOpenMemHandle(&s,all[3*p+0],cudaIpcMemLazyEnablePeerAccess) != cudaSuccess
            || cudaIpcOpenMemHandle(&h,all[3*p+1],cudaIpcMemLazyEnablePeerAccess) != cudaSuccess
            || cudaIpcOpenMemHandle(&tt,all[3*p+2],cudaIpcMemLazyEnablePeerAccess) != cudaSuccess)
          throw std::runtime_error("all2all:direct: cudaIpcOpenMemHandle failed");
        direct.rays[p] = (RayOnly *)s;
        direct.hits[p] = (HitOnly *)h;
        direct.tTable[p] = (float *)tt;
      }
    }

    void MPIAll2all::pushRaysDirect()
    {
      auto device = context->devices[0];
      PLD *pld = getPLD(device);
      const auto &cnt = pld->perIslandPeer.rayCount;
      direct.prefix[0] = 0;
      for (int p = 0; p < direct.nPeers; p++)
        direct.prefix[p+1] = direct.prefix[p] + cnt[p];
      pld->numRemoteRaysReceived = direct.prefix[direct.nPeers];
      const int n = device->rayQueue->numActive;
      __rtc_launch(device->rtc,k_pushRaysDirect,
                   divRoundUp(n,(int)DIRECT_RAYS_PER_BLOCK)*direct.nPeers,256,
                   direct,device->rayQueue->traceAndShadeReadQueue.rays,n);
      device->rtc->sync();
      BN_MPI_CALL(Barrier(context->world.comm));
    }

    void MPIAll2all::pushHitsDirect()
    {
      auto device = context->devices[0];
      PLD *pld = getPLD(device);
      device->rtc->sync();
      const int M = pld->numRemoteRaysReceived;
      __rtc_launch(device->rtc,k_pushTHitsDirect,
                   divRoundUp(M,256),256,
                   direct,pld->stagedRayQueue,M);
      device->rtc->sync();
      BN_MPI_CALL(Barrier(context->world.comm));
      __rtc_launch(device->rtc,k_pushWinnerHitsDirect,
                   divRoundUp(M,(int)DIRECT_RAYS_PER_BLOCK),256,
                   direct,pld->stagedRayQueue,pld->recv.raysOnly,M);
      device->rtc->sync();
      BN_MPI_CALL(Barrier(context->world.comm));
    }

    void MPIAll2all::traceRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs)
    {
      double t0 = getCurrentTime();
      ensureAllOurQueuesAreLargeEnough();
      exchangeHowManyRaysEachDeviceHas();
    
      if (useDirect) pushRaysDirect(); else sendAndReceiveRays();
    
      traceAllReceivedRays(worlds,rngSeed,needHitIDs);
    
      if (useDirect) pushHitsDirect(); else sendAndReceiveHits(needHitIDs);
      /* hit IDs (ID and depth channels, generation 0 only) always go
         over MPI, in every exchange mode */
      if (needHitIDs)
        exchangeHitData(&PLD::Buffers::hitIDs);
      mergeReceivedHitsWithOriginalRays(needHitIDs);
    }
  
  }
}
