// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/* w4b: BARNEY_W4B_PDL=1 lets the fused shade kernel of a generation run
   in the tail of its m3 (triangles-only trace) launch.
   - m3 executes griddepcontrol.launch_dependents at the start of every
     block, so the shade kernel (launched with programmatic stream
     serialization) is dispatched once every m3 block is resident.
   - each m3 block (one warp, 32 rays) publishes its queue chunk when it
     ends: __syncwarp, then lane 0 st.release buf[4+slot] = chunk+1 with
     slot = blockIdx.x (mode 32, default: dispatch order) or
     slot = atomicAdd(&buf[0],1) (completion order).
   - the shade is launched with exactly one warp per m3 chunk; warp t
     (static: blockIdx order; no ticket atomics: they serialize at L2)
     polls buf[4+t] (relaxed, nanosleep backoff) until != 0, clears it
     and shades that chunk. Slots are self-cleaning (no memset).
   - no acquire loads / __threadfence: both are CCTL.IVALL in SASS and
     flush the SM's L1 under the m3 warps; the hit records are read
     .cg and their address depends on the polled value.
   - dispatch order keeps the next queue coherent (completion order
     scatters it: next m3 +40..55 us); that queue comes out reversed,
     so the m3 of gens 1 and 2 walks forward (fwdMask), and gen 1 first
     runs the last rot/1024 of its queue (stragglers' outputs).
   No deadlock: the shade starts only when all m3 blocks have been
   dispatched, so spinning shade warps never hold resources m3 needs.
   Runtime knob BN_W4B="genMask,fwdMask,sleep,shift,rot,rotMask":
   generations (bit g) whose m3 publishes and whose shade overlaps, plus
   mode bits 8 (no PDL attribute), 16 (plain PDL, griddepcontrol.wait),
   32 (dispatch-order slots) (default BARNEY_W4B_MASK); fwdMask bit g =
   m3 of generation g walks its blocks in queue order instead of reversed
   (when w3b has no permutation for it); a waiting shade warp polls after
   sleep ns, doubling up to sleep<<shift (buf[3] = sleep | shift<<16);
   rot / rotMask: see BARNEY_W4B_ROT. */
#ifndef BARNEY_W4B_PDL
# define BARNEY_W4B_PDL 1
#endif
/* default 39 = gens 0,1,2 + mode 32 (dispatch-order slots); fwd 6 = the
   m3 of gens 1 and 2 walks forward: their queues come out of the
   previous shade in m3 dispatch order, which is already reversed
   (ab1: 4.2M -2.0%, 125M -3.5% vs m3) */
#ifndef BARNEY_W4B_MASK
# define BARNEY_W4B_MASK 39
#endif
#ifndef BARNEY_W4B_FWD
# define BARNEY_W4B_FWD 6
#endif
/* rot (1/1024 of the chunks): the m3 of a fwd generation whose input
   queue came from an overlapped shade first runs the last rot/1024 of
   its queue (last first: the outputs of the previous m3's stragglers,
   appended last), then the rest forward */
#ifndef BARNEY_W4B_ROT
# define BARNEY_W4B_ROT 32
#endif
/* generations (bit g) the rotation applies to */
#ifndef BARNEY_W4B_ROTMASK
# define BARNEY_W4B_ROTMASK 2
#endif
/* shade warps poll their chunk every ~this many ns */
#ifndef BARNEY_W4B_SLEEP
# define BARNEY_W4B_SLEEP 256
#endif
#ifndef BARNEY_W4B_SHIFT
# define BARNEY_W4B_SHIFT 3
#endif
#if BARNEY_W4B_PDL && defined(__CUDACC__)
#include <map>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
namespace BARNEY_NS { namespace rtc { namespace w4b {
  struct State {
    uint32_t *buf = 0; uint32_t cap = 0;
    /*! the previous fused shade of this stream overlapped its m3 */
    bool lastOverlapped = false;
    /*! chunks the last m3 launch published (0 = none): the next fused
        shade launch on this stream consumes them */
    uint32_t pending = 0;
    /*! w11c: this frame's gen 0 ran the ray raster (no m3, no overlap):
        the gen-1 queue comes out of the shade in forward order */
    bool w11cGen0 = false;
  };
  inline State &state(const void *stream)
  {
    static std::map<const void *,State> m;
    return m[stream];
  }
  inline const int *cfg()
  {
    static int c[6] = {-1,-1,-1,-1,-1,-1};
    if (c[0] < 0) {
      c[0] = BARNEY_W4B_MASK; c[1] = BARNEY_W4B_FWD;
      c[2] = BARNEY_W4B_SLEEP; c[3] = BARNEY_W4B_SHIFT;
      c[4] = BARNEY_W4B_ROT; c[5] = BARNEY_W4B_ROTMASK;
      const char *e = getenv("BN_W4B");
      if (e) sscanf(e,"%d,%d,%d,%d,%d,%d",&c[0],&c[1],&c[2],&c[3],&c[4],&c[5]);
    }
    return c;
  }
  /*! grow the slot buffer to nChunks */
  inline void ensure(State &s, uint32_t nChunks)
  {
    if (nChunks + 4 > s.cap) {
      if (s.buf) cudaFree(s.buf);
      s.cap = nChunks + nChunks/8 + 4;
      cudaMalloc(&s.buf,s.cap*sizeof(uint32_t));
      cudaMemset(s.buf,0,s.cap*sizeof(uint32_t));
      const uint32_t sl = (uint32_t)(cfg()[2] & 0xffff) | ((uint32_t)cfg()[3] << 16)
        | ((cfg()[0] & 16) ? 0x80000000u : 0u);
      cudaMemcpy(s.buf+3,&sl,sizeof(sl),cudaMemcpyHostToDevice);
    }
  }
  /*! host, before an m3 launch of nChunks blocks of generation gen */
  inline uint32_t *prepare(const void *stream, int gen, uint32_t nChunks,
                           bool fusedShadeFollows)
  {
    State &s = state(stream);
    s.pending = 0;
    if (!fusedShadeFollows || gen < 0 || gen > 2 || !((cfg()[0] >> gen) & 1)
        || nChunks == 0 || (nChunks & 3))
      return 0;
    ensure(s,nChunks);
    s.pending = nChunks;
    // mode 16: plain PDL (shade waits for the whole m3): no publishing
    if (cfg()[0] & 16) return 0;
    /* mode 32: slot = m3 dispatch index (shade order = m3 block order,
       keeps the next queue coherent); else the completion order */
    return (cfg()[0] & 32) ? (uint32_t *)((uintptr_t)s.buf | 1) : s.buf;
  }
  /*! mode bits of BN_W4B genMask: 8 = publish + tickets but launch the
      shade without the PDL attribute (cost of the mechanism alone);
      16 = plain PDL: shade does griddepcontrol.wait, normal mapping */
  inline int mode() { return cfg()[0] & 24; }
  /*! host: m3 block order of generation gen for w3b::Ctl::ord: bit 0 =
      forward (BN_W4B fwdMask), bits 1.. = rot (only when the previous
      fused shade overlapped its m3 and gen is in rotMask) */
  inline uint32_t order(const void *stream, int gen)
  {
    State &s = state(stream);
    /* w11c: gen 1 after a raster gen 0 walks its (forward) queue
       reversed, as m3 walks a queue the shade did not reverse
       (BN_W11C_G1ORD overrides: the w3b ord word) */
    if (gen == 1 && s.w11cGen0) {
      static int g1 = -2;
      if (g1 == -2) { const char *e = getenv("BN_W11C_G1ORD"); g1 = e ? atoi(e) : 0; }
      return (uint32_t)g1;
    }
    if (gen < 0 || gen > 2 || !((cfg()[1] >> gen) & 1)) return 0;
    uint32_t o = 1;
    if (s.lastOverlapped && ((cfg()[5] >> gen) & 1))
      o |= (uint32_t)(cfg()[4] & 1023) << 1;
    return o;
  }
  /*! host, at the fused shade launch: the published chunk count (and
      consume it), 0 = launch normally */
  inline uint32_t take(const void *stream)
  {
    State &s = state(stream);
    const uint32_t n = s.pending; s.pending = 0;
    s.lastOverlapped = n != 0 && !(cfg()[0] & 24);
    return n;
  }
} } }
#endif
