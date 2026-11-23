// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/* w11b: BARNEY_W11B_TL=1 (debug, default 0) per-warp timeline of the
   trace and shade kernels: lane 0 of every warp appends {start, mid,
   end (globaltimer low 32 bits), smid | tag << 16} to a device buffer;
   the host writes the buffer to $BN_W11B_TL (file) after frame
   $BN_W11B_TLF (default 30) and exits. tag: 3 = m3/m3q, 30 = m3r/m3rq,
   19 = m19* (w5b any-hit; m16* in m7b), 100+g = shade of generation g. mid = shade poll done. */
#ifndef BARNEY_W11B_TL
# define BARNEY_W11B_TL 0
#endif
#if BARNEY_W11B_TL
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
namespace w11b {
  static const uint32_t TLCAP = 24u<<20;
  /*! process-wide buffer (inline: one instance across TUs); [0].x = count */
  inline uint4 *tlBuf()
  {
    static uint4 *p = 0;
    if (!p) {
      cudaMalloc(&p,(size_t)(TLCAP+1)*sizeof(uint4));
      cudaMemset(p,0,sizeof(uint4));
    }
    return p;
  }
  inline void tlFrameDone()
  {
    static int frame = 0;
    const char *f = getenv("BN_W11B_TL");
    if (!f) return;
    const char *fe = getenv("BN_W11B_TLF");
    const int F = fe ? atoi(fe) : 30;
    if (++frame != F) return;
    cudaDeviceSynchronize();
    uint4 hd; cudaMemcpy(&hd,tlBuf(),sizeof(hd),cudaMemcpyDeviceToHost);
    const uint32_t n = hd.x < TLCAP ? hd.x : TLCAP;
    uint4 *h = (uint4 *)malloc((size_t)n*sizeof(uint4));
    cudaMemcpy(h,tlBuf()+1,(size_t)n*sizeof(uint4),cudaMemcpyDeviceToHost);
    FILE *o = fopen(f,"wb"); fwrite(h,sizeof(uint4),n,o); fclose(o);
    fprintf(stderr,"w11b TL: %u records -> %s\n",n,f);
    exit(0);
  }
}
# ifdef __CUDACC__
static __device__ uint4 *g_w11bTL;
static inline void w11bTLBind()
{
  static bool done = false;
  if (!done) {
    done = true; uint4 *p = w11b::tlBuf();
    cudaMemcpyToSymbol(g_w11bTL,&p,sizeof(p));
  }
}
#  if defined(__CUDA_ARCH__)
__device__ __forceinline__ uint32_t w11bNow()
{
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (uint32_t)t;
}
__device__ __forceinline__ void w11bRec(uint32_t t0, uint32_t t1, uint32_t tag)
{
  uint4 *b = g_w11bTL;
  if (!b || (threadIdx.x & 31)) return;
  uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  const uint32_t t2 = w11bNow();
  const uint32_t i = atomicAdd(&b[0].x,1u);
  if (i < w11b::TLCAP) b[1+i] = make_uint4(t0,t1,t2,sm | (tag << 16));
}
struct W11bShadeRec {
  uint32_t t0, t1, tag;
  __device__ W11bShadeRec(uint32_t g) : t0(w11bNow()), t1(0), tag(100+g) {}
  __device__ ~W11bShadeRec() { w11bRec(t0,t1 ? t1 : t0,tag); }
};
#  endif
# endif
#endif
