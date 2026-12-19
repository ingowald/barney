// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/DeviceGroup.h"
#include "native/render/Ray.h"
#include "native/render/HitIDs.h"

namespace BARNEY_NS {
  namespace native {
    
    struct SingleQueue {
      void alloc(rtc::Device *rtc, int size);
      void free(rtc::Device *rtc);
    
      /*! the actual rays, will all need to be sent every cycle */
      Ray   *rays   = nullptr;
    
      /*! must be sent over the network, but only for generation 0 */
      HitIDs *hitIDs = nullptr;
    
      /*! information we track per ray, but which will NOT be sent over
        the network */
      PathState *states = nullptr;

      /*! BARNEY_RAY_SPLIT (Ray.h): != 0 when this frame's queues use the
          split hot/miss-color layout; the queue capacity (miss colors
          start at rays + 64*raySplitCap bytes). Set per frame by
          Context::generateRays on both queues. */
      int raySplitCap = 0;
      /*! p6: split frames traced with m13 (stochastic coverage): the
          trace's coverage filter advances the ray's rngSeed in
          PathState::splitRng, so the gen-0 states are written by
          generateRays and the CAMVIRT gen-0 shade takes the (advanced)
          seed from there instead of recomputing it. Set per frame by
          Context::generateRays on both queues. */
      int splitRngLive = 0;
    };
  
    /*! trace launch params (OptixGlobals) passed as a kernel argument */
    struct alignas(16) TraceLPBlob { uint32_t w[128]; };

/* fused resolve+shade for lean-matte triangle worlds (no m8 launch) */
#ifndef BARNEY_SHADE_FUSED
# define BARNEY_SHADE_FUSED 1
#endif
/* w10: gen-0 shadow rays are not traced in generation 1 (mixed with the
   bounce rays, closest-hit walk) but deferred into the generation-2
   launch (any-hit kernel m19, was m16). The gen-0 fused shade (G0) writes them
   into its own READ queue (camera rays, dead after G0) at [B, B+nS0),
   B = number of camera rays; the gen-1 shade appends behind them on the
   same counter, so the gen-2 read queue is [B, B+nS0+c1) of that
   buffer (read pointers offset by B for the gen-2 trace + shade).
   Kernel-only frames with the fused G0 kernel only; env BN_W10_DEFER=0
   turns it off at run time. Queue capacity 4 rays per pixel (B + nS0 +
   c1 <= n0 + n0 + 2*nB0). */
#ifndef BARNEY_W10_DEFER
# define BARNEY_W10_DEFER 0 /* off: neutral-to-worse once w9b lane refill is in (m6 A/B +3.4%) */
#endif
    struct RayQueue {
      
      /*! device data for a given ray queue, tracking both current ray
          queue (the one we're currently shading and/or tracing) as
          well as a secondary queue to write newly generated rays into
          (for raygen or shade output) */
      struct DD {
        struct {
          /*! depth and inst/prim/obj IDs of closest surface or volume
              _irrespective of opacity or stochastic sampling. during
              distributed trace these do need to get tracked/reduced
              across all GPUs */
          HitIDs    *hitIDs;
          
          /*! the actual rays (and hits). during distributed trace
              these do need to get tracked/reduced across all GPUs */
          Ray       *rays;
          
          /*! hit-independent shading state that is _only_ relevant to
              shading, not during trace or intersection - and which
              thus does _not_ have to be tracked/reduced across
              different gpus */
          PathState *states;
          
          /*! number of rays in this queue */
          int numActive;
        } /* !current generation of rays; the one we're currently
             tracing or shading */currentGen;
        
        struct {
          Ray       *rays;
          PathState *states;
          /*! pointer to atomically writable int that tracks number of
              rays written into this queue */
          int       *pNumActive;
        } nextGen;
      };
      
      RayQueue(Device *device);
      ~RayQueue();

      DD getDD() const;
      
      int readNumActive();
      /*! readNumActive in two phases: issue the count copy (no sync),
          then sync and read it. Lets several devices (and other queued
          work) overlap with one host wait. */
      void issueReadNumActive();
      int  finishReadNumActive();
      /*! how many rays are active in the *READ* queue */
      int numActiveRays() const;
    
      int *h_numActive = 0;

      /*! the read queue, where local kernels operating on rays (trace
        and shade) can read rays from. this is actually a misnomer
        becasue both shade and trace can actually modify trays (and
        thus, strictly speaking, are 'writing' to those rays), but
        haven't yet found a better name */
      SingleQueue traceAndShadeReadQueue;

      /*! the queue where local kernels that write *new* rays
        (ie, ray gen and shading) will write their rays into */
      SingleQueue receiveAndShadeWriteQueue;

      /*! current write position in the write queue (during shading and
        ray generation) */
      int *_d_nextWritePos  = 0;
      /*! set by traceRaysLocally when the resolve kernel was skipped:
          the shading kernel resolves the hit records (fused path) */
      bool        deferredResolve = false;
      const void *deferredAccel   = nullptr;
      /*! hit IDs the deferred resolve has to record (null: none) */
      HitIDs     *deferredHitIDs  = nullptr;
    
      /*! how many rays are active in the *READ* queue */
      int  numActive = 0;
      int  size      = 0;

      Device *device = 0;

      void resetWriteQueue();

      /*! the write-position counter is known to be 0 on the stream
          (reset by resetWriteQueue or by the end-of-shade kernel) */
      bool counterIsZero = false;
      /*! host copy of trace launch params already on the device for
          generation 'preparedGen' (-1: none), see Context::prepareTraceLP */
      alignas(16) uint8_t preparedLP[512];
      int   preparedGen  = -1;
      /*! kernel-only frame: the end-of-shade kernel writes {count, seq}
          as one 8-byte word to h_numActive[0..1]; the host polls seq */
      int   countSeq     = 0;
      Ray  *preparedRays = nullptr;

      /*! swap the two ray queues, where the just received queue becomes
        the new trace queue, etc

        - primID/instID/objID need ONLY be sent along for the first generation

        - shade info will always remain on the rank that generated.
      */
      void swapAfterShade();
      void swapAfterGeneration();
      void swapAfterCycle(int cycleID, int numCycles);

      void resize(int newSize);
#if BARNEY_W10_DEFER
      /*! second append counter (= _d_nextWritePos + 1): the deferred
          gen-0 shadow rays, then the gen-1 shade output behind them */
      int *_d_deferPos = 0;
      /*! 1: G0 deferred its shadow rays into the (then read) queue at
          w10Base; the gen-1 shade appends behind them */
      int  w10Phase = 0;
      int  w10Base  = 0;
      /*! trace mode (splitTrace) of the last launch that set
          deferredResolve: defer only into the opaque wide kernels (3, 6
          at gen 0; gen 2 then runs m19). Not m13 (stochastic coverage:
          its filter keys coin flips on the ray's neighbourhood in the
          queue, see perf-out/w10/LOG.md) */
      int  w10TraceMode = 0;
      /*! instances in the traced world (p6 deferral rule) */
      int  w10NumInstances = 0;
      /*! the read queue's pointers are offset by w10Base (gen 2) */
      bool w10ReadOfs = false;
      SingleQueue w10Saved;
      /*! q with every array offset by 'base' rays (ray stride as the
          frame's layout: 32-B hot records or 144-B rays) */
      static SingleQueue w10Offset(const SingleQueue &q, int base);
      void w10ApplyReadOfs();
      void w10ClearReadOfs();
      /*! p6: does deferring pay for this frame configuration? On blobs
          the deferred shadow rays cost m19 about what they saved in gen 1
          and the shade side wins (-4%); on the instanced scene they cost
          m19 ~20% more than they saved (+0.4%). Neither the counts nor
          the scene size known before G0 separate the two, so the frame
          time decides: after a warm-up frame in each mode, one frame without and one
          with deferral (the frames themselves are exact either way), the
          faster mode is kept; the pair is re-measured every PERIOD
          frames (difference averaged) and from scratch whenever the
          configuration (ray count, trace mode) changes.
          Measured (perf-out/p6/LOG.md) it is NOT reliable at the start
          of a run: the first frames of each mode are not steady state
          (blobs 125M: wrong pick 2 of 4 runs), so it is opt-in only.
          BN_W10_DEFER: 0 off, 1 always, 2 instance rule (default: defer
          only into worlds of at most BN_W10_MAXINST instances, default 1:
          blobs gains 3.6-3.8%, the 3x3-instance scene loses 0.3-0.5%),
          3 this tuner. */
      struct W10Tuner {
        enum { PERIOD = 256 };
        long long key   = -1;   //!< (numRays, trace mode) being tuned
        int  frame      = 0;    //!< frames since (re)start
        int  choice     = 1;    //!< 1: defer
        bool eligible   = false;//!< G0 asked this frame
        int  tried      = 1;    //!< what this frame did
        double tOff     = 0.;   //!< frame time of the last 'off' frame
        double diff     = 0.;   //!< averaged t(on) - t(off), seconds
        int  nDiff      = 0;
        /*! G0 (host): defer this frame? */
        bool want(long long k);
        /*! end of frame (host): its duration */
        void observe(double seconds);
      } w10Tune;
#endif
    };

  }
}
