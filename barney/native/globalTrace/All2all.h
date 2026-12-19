// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "barney/native/Context.h"
#include "barney/native/render/Ray.h"
#include "barney/native/render/HitIDs.h"
#if BARNEY_HAVE_NCCL
/* as in nccl.h, which is included only in All2all.cu: its cuda_fp16.h
   clashes with barney's own 'half' in host-compiled files */
typedef struct ncclComm* ncclComm_t;
typedef struct ncclWindow_vidmem* ncclWindow_t;
#endif

namespace BARNEY_NS {
  namespace native {

    struct MPIContext;
  
    /*! all2all:direct - every peer's ray and hit receive buffers,
        mapped into this process with CUDA IPC (self = own) */
    struct DirectPeerPtrs {
      enum { MAX = 8 };
      RayOnly *rays[MAX];       // peers' ray receive buffers
      float   *tTable[MAX];     // peers' hit-distance tables
      HitOnly *hits[MAX];
      int      prefix[MAX+1];   // first ray of rank r in a staged queue
      int      nPeers, myRank;
    };

    struct MPIAll2all : public GlobalTraceImpl
    {
      struct PLD {
        struct Buffers {
          RayOnly *raysOnly = 0;
          HitOnly *hitsOnly = 0;
          /*! hit IDs (and ID-pass depth) of the rays we traced (send)
              or that peers traced for our rays (recv); only used if
              trace was asked to produce hit IDs. note that
              send.hitIDs is also what the local trace writes into */
          HitIDs  *hitIDs   = 0;
        } send, recv;
        Ray *stagedRayQueue = 0;
        /*! all2all:direct - [rank][staged ray] hit distances of every
            rank (each rank writes its row into every peer's table) */
        float *tTable = 0;
#if BARNEY_HAVE_NCCL
        /*! all2all:lsa - recv.raysOnly, recv.hitsOnly and tTable live
            in one NCCL symmetric window */
        void *lsaBuf = 0;
        ncclWindow_t lsaWin = 0;
#endif
        Ray *savedOriginalRayQueue;
        HitIDs *savedOriginalHitIDs;
        int  savedOriginalRayCount;
        int currentSize = 0;
        struct {
          std::vector<int> rayCount;
          // std::vector<int> rayOffset;
        } perIslandPeer;
        int numRemoteRaysReceived;
      };
    
      PLD *getPLD(Device *device);

      std::vector<PLD> perLogical;
    
      MPIAll2all(MPIContext *context);
#if BARNEY_HAVE_NCCL
      /*! BARNEY_CONFIG=all2all:nccl - ray and hit exchange as grouped
          ncclSend/ncclRecv on the device stream (NVLink copies driven by
          the GPU, no MPI_Waitall); ray counts still go over MPI */
      ncclComm_t ncclComm = 0;
#endif
      bool useNccl = false;
      /*! BARNEY_CONFIG=all2all:direct - kernels write rays into the
          peers' staged queues and hits into the owners' receive buffers
          over NVLink (CUDA IPC, one node); no pack/unpack kernels and no
          data through MPI (a barrier after each push) */
      bool useDirect = false;
      /*! BARNEY_CONFIG=all2all:lsa - the direct mode with the peer
          buffers in an NCCL symmetric window (ncclMemAlloc +
          ncclCommWindowRegister, peers via ncclGetPeerDevicePointer)
          instead of CUDA IPC: works across the nodes of one NVLink
          domain (NVL72) */
      bool useLsa = false;
      DirectPeerPtrs direct = {};
      void exchangeDirectHandles();
      void pushRaysDirect();
      void pushHitsDirect();
      void traceRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs) override;

      // ====================== helper fcts ======================

      // step 1: have all ranks exchange which (global) device has how
      // many rays (needed to set up the send/receives)
      void exchangeHowManyRaysEachDeviceHas();
    
      // step 2: 'broadcast' all rays to resp every other (global)
      // device within the same island as the broadcasting device. at
      // end of this stage every device shold have a local copy of all
      // the rays that any other device on the same island has.
      void sendAndReceiveRays();

      // step 3: trace all rays on each device
      void traceAllReceivedRays(const std::vector<World *> &worlds, uint32_t rngSeed, bool needHitIDs);

      // step 4: send all traced hits back to devices that originally
      // sent the rays, and correspondingly receive those from others
      void sendAndReceiveHits(bool needHitIDs);

      /*! helper for sendAndReceiveHits: exchanges one kind of
          per-ray hit data (HitOnly, or HitIDs), using the given
          send/recv buffers of each PLD */
      template<typename T>
      void exchangeHitData(T *PLD::Buffers::*buffer);

      // step 5: merge all the received hits back with the rays that
      // spawend them, and write them into local ray queue.
      void mergeReceivedHitsWithOriginalRays(bool needHitIDs);

      // maintenance: make sure that our own queus are big enough for
      // whatever ray queues barney local uses.
      void ensureAllOurQueuesAreLargeEnough();
      MPIContext *const context;
      // if set, we'll do all sends/recvs within a single mpi_all2all
      // call, instead of doing N indiviusal isends and N
      // indiv. irecvs. only works for one gpu per rank.
      bool opt_mpi;
    };

  }
}

