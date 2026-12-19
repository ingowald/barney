// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <cstdlib>
#include "native/render/RayQueue.h"
#include "native/Context.h"
#include "native/FromEnv.h"

namespace BARNEY_NS {
  namespace native {
    
    RayQueue::RayQueue(Device *device)
      : device(device)
    {
      auto rtc = device->rtc;
      h_numActive = (int*)rtc->allocHost(4*sizeof(int));
      h_numActive[0] = h_numActive[1] = 0;

      // resize(rayQueueSize);
    }
    
    RayQueue::~RayQueue()
    {
      auto rtc = device->rtc;
      traceAndShadeReadQueue.free(rtc);
      receiveAndShadeWriteQueue.free(rtc);
      if (_d_nextWritePos) rtc->freeMem(_d_nextWritePos);
      rtc->freeHost(h_numActive);
    }

    void SingleQueue::alloc(rtc::Device *rtc, int size)
    {
      rays = (Ray *)rtc->allocMem(size*sizeof(Ray));
      states = (PathState *)rtc->allocMem(size*sizeof(PathState));
      hitIDs = (HitIDs *)rtc->allocMem(size*sizeof(HitIDs));
    }
  
    void SingleQueue::free(rtc::Device *rtc)
    {
      if (rays) rtc->freeMem(rays);
      if (hitIDs) rtc->freeMem(hitIDs);
      if (states) rtc->freeMem(states);
      rays   = 0;
      hitIDs = 0;
      states = 0;
    }
  
    RayQueue::DD RayQueue::getDD() const
    {
      RayQueue::DD dd;

      dd.currentGen.hitIDs
        = traceAndShadeReadQueue.hitIDs;
      dd.currentGen.rays
        = traceAndShadeReadQueue.rays;
      dd.currentGen.states
        = traceAndShadeReadQueue.states;
      dd.currentGen.numActive
        = numActive;

      dd.nextGen.rays
        = receiveAndShadeWriteQueue.rays;
      dd.nextGen.states
        = receiveAndShadeWriteQueue.states;
      dd.nextGen.pNumActive
        = _d_nextWritePos;
      
      return dd;
    }

    int RayQueue::readNumActive()
    {
      issueReadNumActive();
      return finishReadNumActive();
    }

    void RayQueue::issueReadNumActive()
    {
      SetActiveGPU forDuration(device);
      device->rtc->copyAsync(h_numActive,_d_nextWritePos,sizeof(int));
    }

    int RayQueue::finishReadNumActive()
    {
      SetActiveGPU forDuration(device);
      device->rtc->sync();
      numActive = *h_numActive;
      if (FromEnv::logQueues)
        printf("#bn: ## ray queue read numactive %i\n",numActive);
      return *h_numActive;
    }
    
    /*! how many rays are active in the *READ* queue */
    int RayQueue::numActiveRays() const
    {
      return numActive;
    }
    
    void RayQueue::resetWriteQueue()
    {
      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      /* stream-ordered before the kernel that appends; the host never
         reads the counter here, so no sync */
      rtc->memsetAsync(_d_nextWritePos,0,sizeof(int));
      counterIsZero = true;
    }
    
    void RayQueue::swapAfterGeneration()
    {
      if (FromEnv::logQueues)
        printf("#bn(%i): ## ray queue swap (after generation)\n",
               device->globalRank());
      std::swap(receiveAndShadeWriteQueue.rays, traceAndShadeReadQueue.rays);
      std::swap(receiveAndShadeWriteQueue.states, traceAndShadeReadQueue.states);
      std::swap(receiveAndShadeWriteQueue.hitIDs, traceAndShadeReadQueue.hitIDs);
    }

    void RayQueue::swapAfterCycle(int cycleID, int numCycles)
    {
      if (FromEnv::logQueues)
        printf("#bn(%i): ## ray queue swap after cycle (cycle %i/%i)\n",
               device->globalRank(),cycleID,numCycles);
      std::swap(receiveAndShadeWriteQueue.rays, traceAndShadeReadQueue.rays);
      std::swap(receiveAndShadeWriteQueue.hitIDs, traceAndShadeReadQueue.hitIDs);
    }
    void RayQueue::swapAfterShade()
    {
      if (FromEnv::logQueues)
        printf("#bn(%i): ## ray queue swap after cycle (after shade)\n",
               device->globalRank());
      std::swap(receiveAndShadeWriteQueue.rays, traceAndShadeReadQueue.rays);
      std::swap(receiveAndShadeWriteQueue.states, traceAndShadeReadQueue.states);
      std::swap(receiveAndShadeWriteQueue.hitIDs, traceAndShadeReadQueue.hitIDs);
    }
  
#if BARNEY_W10_DEFER
    SingleQueue RayQueue::w10Offset(const SingleQueue &q, int base)
    {
      SingleQueue o = q;
      const size_t rs = q.raySplitCap ? (size_t)RAY_HOT_BYTES : sizeof(Ray);
      o.rays   = (Ray *)((uint8_t *)q.rays + rs*(size_t)base);
      o.states = q.states + base;
      o.hitIDs = q.hitIDs ? q.hitIDs + base : nullptr;
      return o;
    }
    void RayQueue::w10ApplyReadOfs()
    {
      if (w10ReadOfs) return;
      w10Saved = traceAndShadeReadQueue;
      traceAndShadeReadQueue = w10Offset(traceAndShadeReadQueue,w10Base);
      w10ReadOfs = true;
    }
    bool RayQueue::W10Tuner::want(long long k)
    {
      if (k != key) { key = k; frame = 0; nDiff = 0; diff = 0.; choice = 1; }
      eligible = true;
      // frames 0 (on), 1 (off): warm-up, each mode's first frame pays
      // first-touch costs (e.g. the trace scratch grows for the larger
      // non-deferred gen-1 launch); 2: off, 3: on: measured; then the
      // choice. The pair is re-measured every PERIOD frames (wraps to 2)
      tried = (frame == 1 || frame == 2) ? 0 : frame == 3 ? 1 : choice;
      return tried != 0;
    }
    void RayQueue::W10Tuner::observe(double seconds)
    {
      if (!eligible) return;
      eligible = false;
      if (frame == 2) tOff = seconds;
      else if (frame == 3) {
        const double d = seconds - tOff;
        diff = nDiff ? 0.5*(diff + d) : d;
        nDiff++;
        choice = diff <= 0. ? 1 : 0;
        static const bool log = getenv("BN_W10_LOG") != nullptr;
        if (log)
          printf("#bn w10 tuner: off %.3f ms on %.3f ms avg diff %.3f ms -> %s\n",
                 tOff*1e3,seconds*1e3,diff*1e3,choice ? "defer" : "no defer");
      }
      if (++frame > PERIOD + 3) frame = 2;
    }
    void RayQueue::w10ClearReadOfs()
    {
      if (!w10ReadOfs) return;
      traceAndShadeReadQueue = w10Saved;
      w10ReadOfs = false;
    }
#endif

    void RayQueue::resize(int newSize)
    {
      if (newSize <= size) return;
#if BARNEY_W10_DEFER
      w10ClearReadOfs();
      w10Phase = 0;
#endif
    
      SetActiveGPU forDuration(device);
      auto rtc = device->rtc;
      traceAndShadeReadQueue.free(rtc);
      receiveAndShadeWriteQueue.free(rtc);

      // if (traceAndShadeReadQueue.rays) 
      //   rtc->freeMem(traceAndShadeReadQueue);
      // if (receiveAndShadeWriteQueue)
      //   rtc->freeMem(receiveAndShadeWriteQueue);

#if BARNEY_W10_DEFER
      if (!_d_nextWritePos) {
        _d_nextWritePos = (int*)rtc->allocMem(2*sizeof(int));
        _d_deferPos = _d_nextWritePos + 1;
        rtc->memsetAsync(_d_deferPos,0,sizeof(int));
      }
#else
      if (!_d_nextWritePos) 
        _d_nextWritePos = (int*)rtc->allocMem(sizeof(int)); 
#endif

      // traceAndShadeReadQueue = (Ray*)rtc->allocMem(newSize*sizeof(Ray));
      // receiveAndShadeWriteQueue = (Ray*)rtc->allocMem(newSize*sizeof(Ray));
      traceAndShadeReadQueue.alloc(rtc,newSize);
      receiveAndShadeWriteQueue.alloc(rtc,newSize);
        
      size = newSize;

      resetWriteQueue();
    }
    
  }
}

    
