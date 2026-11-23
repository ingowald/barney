// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* w11d: early split clipping (Ernst & Greiner 2007, with Dammertz-style
   box/triangle area test) of the triangle BLAS references, before the
   SAH build. A triangle whose box is large (half area > minFrac x the
   mean prim box) and loose (half area > alpha x the triangle's area) is
   cut at the middle of its box's longest axis, recursively (maxDepth),
   and every piece becomes a reference with the box of (triangle clipped
   to its cell), enlarged by a few ulps of the triangle box and clamped
   to it. Each reference keeps the full triangle (prims[] and triV hold
   the same geomID / primID / vertices), so a hit is the same t, u, v
   whichever reference finds it (a second test of the same triangle at
   the same t is not < tmax: no change). The leaf ref offset has 27 bits
   (WideNode4::OFS_BITS): the threshold is doubled until the references
   fit the budget and that limit. Included in Group.cu (namespace rtc). */
#pragma once

namespace w11d {

  struct Cfg { float alpha, minFrac, budget; int maxDepth; };

  __device__ inline float ha3(const box3f &b)
  {
    const float dx = b.upper.x-b.lower.x, dy = b.upper.y-b.lower.y,
      dz = b.upper.z-b.lower.z;
    return dx*dy+dy*dz+dz*dx;
  }
  __device__ inline float axisOf(const vec3f &v, int a)
  { return a == 0 ? v.x : (a == 1 ? v.y : v.z); }

  /*! Sutherland-Hodgman against one axis plane: keep (side 0) p[a] <= v
      or (side 1) p[a] >= v; points on the plane are kept by both */
  __device__ inline int clipPlane(const vec3f *in, int n, vec3f *out,
                                  int a, float v, int side)
  {
    int m = 0;
    for (int i = 0; i < n; i++) {
      const vec3f P = in[i], Q = in[(i+1)%n];
      const float dp = side ? axisOf(P,a) - v : v - axisOf(P,a);
      const float dq = side ? axisOf(Q,a) - v : v - axisOf(Q,a);
      const bool ip = dp >= 0.f, iq = dq >= 0.f;
      if (ip) out[m++] = P;
      if (ip != iq) {
        const float t = dp / (dp - dq);
        vec3f X = P + t*(Q-P);
        // exactly on the plane
        if (a == 0) X.x = v; else if (a == 1) X.y = v; else X.z = v;
        out[m++] = X;
      }
    }
    return m;
  }

  /*! box and area of (triangle ∩ cell); false if empty */
  __device__ inline bool piece(const vec3f T[3], const box3f &cell,
                               const box3f &triBox, float eps,
                               box3f &bb, float &area)
  {
    vec3f A[10], B[10];
    int n = 3;
    A[0] = T[0]; A[1] = T[1]; A[2] = T[2];
    for (int a = 0; a < 3 && n; a++) {
      const float lo = a == 0 ? cell.lower.x : a == 1 ? cell.lower.y : cell.lower.z;
      const float hi = a == 0 ? cell.upper.x : a == 1 ? cell.upper.y : cell.upper.z;
      n = clipPlane(A,n,B,a,lo,1);
      if (!n) break;
      n = clipPlane(B,n,A,a,hi,0);
    }
    if (n < 1) return false;
    box3f b;
    vec3f cr(0.f);
    for (int i = 0; i < n; i++) {
      b = b.including(A[i]);
      if (i >= 2) cr = cr + cross(A[i-1]-A[0],A[i]-A[0]);
    }
    area = 0.5f*length(cr);
    // conservative: enlarge, clamp to the cell and to the triangle box
    b.lower = max(max(b.lower - vec3f(eps),cell.lower),triBox.lower);
    b.upper = min(min(b.upper + vec3f(eps),cell.upper),triBox.upper);
    if (b.lower.x > b.upper.x || b.lower.y > b.upper.y || b.lower.z > b.upper.z)
      return false;
    bb = b;
    return true;
  }

  /*! per prim: count (EMIT 0) or write (EMIT 1, at ofs[i]) the pieces */
  template<bool EMIT>
  __global__ void k_split(const box3f *bounds, const GeomGroup::Prim *prims,
                          int numPrims, const uint8_t *sbt, size_t sbtEntrySize,
                          float thrAbs, float alpha, int maxDepth,
                          uint32_t *count, const uint32_t *ofs,
                          box3f *outB, GeomGroup::Prim *outP)
  {
    const int i = threadIdx.x+blockIdx.x*blockDim.x;
    if (i >= numPrims) return;
    const box3f tb = bounds[i];
    const GeomGroup::Prim prim = prims[i];
    uint32_t k = 0;
    uint32_t o = EMIT ? ofs[i] : 0u;
    if (maxDepth <= 0 || !(ha3(tb) > thrAbs)) {
      if (EMIT) { outB[o] = tb; outP[o] = prim; } else count[i] = 1;
      return;
    }
    const Geom::SBTHeader *h
      = (const Geom::SBTHeader *)(sbt + prim.geomID*sbtEntrySize);
    const vec3i idx = h->triangles.indices[prim.primID];
    vec3f T[3] = { h->triangles.vertices[idx.x],
                   h->triangles.vertices[idx.y],
                   h->triangles.vertices[idx.z] };
    const vec3f ext = tb.upper - tb.lower;
    const float eps = 4.f*1.1920929e-7f*fmaxf(fmaxf(fmaxf(ext.x,ext.y),ext.z),
                                             fmaxf(fmaxf(fabsf(tb.lower.x),fabsf(tb.upper.x)),
                                                   fmaxf(fmaxf(fabsf(tb.lower.y),fabsf(tb.upper.y)),
                                                         fmaxf(fabsf(tb.lower.z),fabsf(tb.upper.z)))));
    box3f st[16]; int sd[16]; int sp = 0;
    st[sp] = tb; sd[sp] = 0; sp++;
    while (sp) {
      sp--;
      const box3f cell = st[sp]; const int d = sd[sp];
      box3f bb; float area;
      if (!piece(T,cell,tb,eps,bb,area)) continue;
      const float A = ha3(bb);
      if (d < maxDepth && sp + 2 <= 16 && A > thrAbs && A > alpha*area) {
        const vec3f e = bb.upper - bb.lower;
        const int ax = (e.x >= e.y && e.x >= e.z) ? 0 : (e.y >= e.z ? 1 : 2);
        const float mid = 0.5f*(axisOf(bb.lower,ax)+axisOf(bb.upper,ax));
        box3f L = bb, R = bb;
        if (ax == 0) { L.upper.x = mid; R.lower.x = mid; }
        else if (ax == 1) { L.upper.y = mid; R.lower.y = mid; }
        else { L.upper.z = mid; R.lower.z = mid; }
        st[sp] = R; sd[sp] = d+1; sp++;
        st[sp] = L; sd[sp] = d+1; sp++;
        continue;
      }
      if (EMIT) { outB[o+k] = bb; outP[o+k] = prim; }
      k++;
    }
    if (k == 0) {
      // (numerically empty: keep the triangle box)
      if (EMIT) { outB[o] = tb; outP[o] = prim; }
      k = 1;
    }
    if (!EMIT) count[i] = k;
  }

  __global__ void k_meanHA(const box3f *b, int n, double *sum)
  {
    const int i = threadIdx.x+blockIdx.x*blockDim.x;
    double v = (i < n) ? (double)ha3(b[i]) : 0.0;
    for (int s = 16; s; s >>= 1) v += __shfl_down_sync(0xffffffffu,v,s);
    if ((threadIdx.x & 31) == 0) atomicAdd(sum,v);
  }

  /*! config: BARNEY_W11D_ESC (0 off) and env BN_W11D_ESC =
      "alpha,minFrac,maxDepth,budget" (maxDepth 0 = off) */
  inline Cfg cfg()
  {
    Cfg c = { BARNEY_W11D_ALPHA, BARNEY_W11D_MINFRAC, BARNEY_W11D_BUDGET,
              BARNEY_W11D_ESC ? BARNEY_W11D_DEPTH : 0 };
    if (const char *e = getenv("BN_W11D_ESC"))
      sscanf(e,"%f,%f,%d,%f",&c.alpha,&c.minFrac,&c.maxDepth,&c.budget);
    return c;
  }

  /*! replaces (bounds, prims, numPrims) by the split references; returns
      true if it did */
  inline bool split(Device *device, box3f *&bounds, GeomGroup::Prim *&prims,
                    int &numPrims, const uint8_t *sbt, size_t sbtEntrySize)
  {
    const Cfg c = cfg();
    if (c.maxDepth <= 0 || numPrims <= 0) return false;
    cudaStream_t s = device->stream;
    double *dsum = 0; uint32_t *cnt = 0, *ofs = 0;
    BARNEY_CUDA_CALL(Malloc((void**)&dsum,sizeof(double)));
    BARNEY_CUDA_CALL(MemsetAsync(dsum,0,sizeof(double),s));
    k_meanHA<<<divRoundUp(numPrims,128),128,0,s>>>(bounds,numPrims,dsum);
    double sum = 0;
    BARNEY_CUDA_CALL(MemcpyAsync(&sum,dsum,sizeof(double),cudaMemcpyDefault,s));
    BARNEY_CUDA_CALL(StreamSynchronize(s));
    BARNEY_CUDA_CALL(Free(dsum));
    BARNEY_CUDA_CALL(Malloc((void**)&cnt,(numPrims+1)*sizeof(uint32_t)));
    BARNEY_CUDA_CALL(Malloc((void**)&ofs,(numPrims+1)*sizeof(uint32_t)));
    void *tmp = 0; size_t tmpBytes = 0;
    cub::DeviceScan::ExclusiveSum(tmp,tmpBytes,cnt,ofs,numPrims+1,s);
    BARNEY_CUDA_CALL(Malloc(&tmp,tmpBytes));
    const double maxRefs = std::min((double)numPrims*(1.0+(double)c.budget),
                                    (double)((1u << WideNode4::OFS_BITS) - 16u));
    float thr = (float)(c.minFrac * sum / numPrims);
    uint32_t total = 0;
    for (int it = 0; it < 24; it++) {
      BARNEY_CUDA_CALL(MemsetAsync(cnt+numPrims,0,sizeof(uint32_t),s));
      k_split<false><<<divRoundUp(numPrims,128),128,0,s>>>
        (bounds,prims,numPrims,sbt,sbtEntrySize,thr,c.alpha,c.maxDepth,cnt,0,0,0);
      cub::DeviceScan::ExclusiveSum(tmp,tmpBytes,cnt,ofs,numPrims+1,s);
      BARNEY_CUDA_CALL(MemcpyAsync(&total,ofs+numPrims,sizeof(uint32_t),cudaMemcpyDefault,s));
      BARNEY_CUDA_CALL(StreamSynchronize(s));
      if ((double)total <= maxRefs) break;
      thr *= 2.f;
    }
    bool did = false;
    if ((double)total <= maxRefs && total > (uint32_t)numPrims) {
      box3f *nb = 0; GeomGroup::Prim *np = 0;
      BARNEY_CUDA_CALL(Malloc((void**)&nb,(size_t)total*sizeof(box3f)));
      BARNEY_CUDA_CALL(Malloc((void**)&np,(size_t)total*sizeof(GeomGroup::Prim)));
      k_split<true><<<divRoundUp(numPrims,128),128,0,s>>>
        (bounds,prims,numPrims,sbt,sbtEntrySize,thr,c.alpha,c.maxDepth,cnt,ofs,nb,np);
      BARNEY_CUDA_CALL(StreamSynchronize(s));
      if (getenv("BN_W11D_STATS"))
        printf("#w11d: ESC alpha %g minFrac %g depth %d: thr %g (mean %g), %i prims -> %u refs (+%.2f%%)\n",
               c.alpha,c.minFrac,c.maxDepth,thr,sum/numPrims,numPrims,total,
               100.0*((double)total/numPrims-1.0));
      BARNEY_CUDA_CALL(Free(bounds)); bounds = nb;
      BARNEY_CUDA_CALL(Free(prims));  prims = np;
      numPrims = (int)total;
      did = true;
    } else if (getenv("BN_W11D_STATS"))
      printf("#w11d: ESC: no split (%u refs for %i prims)\n",total,numPrims);
    BARNEY_CUDA_CALL(Free(tmp));
    BARNEY_CUDA_CALL(Free(cnt));
    BARNEY_CUDA_CALL(Free(ofs));
    return did;
  }
}
