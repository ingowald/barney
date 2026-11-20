// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Treelet-scheduled triangles-only traversal (mode 3), BARNEY_TRI_TREELET.

   The wide BLAS is laid out (Group.cu, treeletRelayout) as a top region
   followed by bottom subtrees of at most T nodes, each contiguous.

   kTop     one thread per ray: TLAS + the top region of every BLAS the ray
            enters (hot, L1-resident nodes). Leaves met there are tested at
            once; each bottom-subtree root the ray hits goes on the ray's
            pending list (instance, root, entry distance), sorted by distance.
   rounds   (BARNEY_TRI_TREELET_ROUNDS, no host synchronization): every live
            ray emits its nearest pending subtree still in front of its
            closest hit; a counting sort by subtree id groups them into
            chunks of up to CH rays of one subtree; kBottom's persistent
            CTAs walk the chunks with a two-stage TMA ring (the pattern of
            tma_stencils' register-tiled z-slab kernels): the elected thread
            loads the next chunk's subtree (one cp.async.bulk of size*128
            bytes, mbarrier complete_tx) while the CTA traverses the current
            one from shared memory.
   kRest    rays with pending subtrees left after the rounds finish them with
            plain loads; kFinish writes the hit records for the resolve
            kernel (m8). */

#ifndef BARNEY_TRI_TREELET
# define BARNEY_TRI_TREELET 0
#endif
#if BARNEY_TRI_TREELET
#ifndef BARNEY_TRI_TREELET_T
# define BARNEY_TRI_TREELET_T 256
#endif
#ifndef BARNEY_TRI_TREELET_ROUNDS
# define BARNEY_TRI_TREELET_ROUNDS 4
#endif
#ifndef BARNEY_TRI_TREELET_P
# define BARNEY_TRI_TREELET_P 16
#endif

namespace tri {
  namespace treelet {
    enum { T = BARNEY_TRI_TREELET_T, P = BARNEY_TRI_TREELET_P, CH = 128,
           SDEP = 32, TDEP = 48 };

    struct State {
      uint32_t n;
      float    *t1, *tmax, *bu, *bv;
      int      *bestPrim, *bestInst;
      uint8_t  *npend, *cursor, *flags;     // flags: 1 = any-hit ray, 2 = done
      uint32_t *pRef, *pInst; float *pDist; // [P][n]
      uint32_t *key, *rank;                 // per ray, this round
      uint32_t *hist, *scan, *nch, *chScan; // [numSub]
      uint32_t *items;                      // [n]
      uint4    *chunks;                     // sub, first, count
      uint32_t *chunkCounter, *totalChunks;
      const TreeletSub *subs;
      uint32_t  numSub;
    };

    __device__ __forceinline__ vec3f fixDirT(vec3f d)
    {
      if (fabsf(d.x) < 1e-6f) d.x = 1e-6f;
      if (fabsf(d.y) < 1e-6f) d.y = 1e-6f;
      if (fabsf(d.z) < 1e-6f) d.z = 1e-6f;
      return d;
    }

    /*! object-space ray of instance 'inst' */
    __device__ __forceinline__
    void objectRay(const InstanceGroup::InstanceRecord *inst, vec3f org, vec3f dir,
                   vec3f &o, vec3f &d, vec3f &rcp)
    {
      o = xfmPoint(inst->worldToObjectXfm,org);
      d = xfmVector(inst->worldToObjectXfm,dir);
      if (d.x == 0.f) d.x = 1e-20f;
      if (d.y == 0.f) d.y = 1e-20f;
      if (d.z == 0.f) d.z = 1e-20f;
      rcp = vec3f(1.f/d.x,1.f/d.y,1.f/d.z);
    }

    /*! the world (accel is set even for out-of-range ray ids) */
    template<typename Class>
    __device__ __forceinline__ const InstanceGroup::DeviceRecord *worldOf(TraceInterface &ti)
    {
      rtc::AccelHandle a = 0; vec3f o, d; float t0, t1; bool tm; int rec;
      Class::getRay(ti,0x7fffffff,a,o,d,t0,t1,tm,rec);
      return (const InstanceGroup::DeviceRecord *)a;
    }

    struct Hit {
      float tmax; int prim, inst; vec2f bary;
    };

    /*! box test of a wide node's 4 children; children sorted near first */
    __device__ __forceinline__
    void boxTest(const WideChildren &wc, const vec3f &rcp, const vec3f &ood,
                 float tmax, float dd[4], uint32_t rf[4])
    {
      const float INF = __int_as_float(0x7f800000);
      rf[0] = wc.rr.x; rf[1] = wc.rr.y; rf[2] = wc.rr.z; rf[3] = wc.rr.w;
      const float LX[4] = {wc.lx.x,wc.lx.y,wc.lx.z,wc.lx.w}, LY[4] = {wc.ly.x,wc.ly.y,wc.ly.z,wc.ly.w};
      const float LZ[4] = {wc.lz.x,wc.lz.y,wc.lz.z,wc.lz.w}, HX[4] = {wc.hx.x,wc.hx.y,wc.hx.z,wc.hx.w};
      const float HY[4] = {wc.hy.x,wc.hy.y,wc.hy.z,wc.hy.w}, HZ[4] = {wc.hz.x,wc.hz.y,wc.hz.z,wc.hz.w};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float x0 = fmaf(LX[k],rcp.x,-ood.x), x1 = fmaf(HX[k],rcp.x,-ood.x);
        const float y0 = fmaf(LY[k],rcp.y,-ood.y), y1 = fmaf(HY[k],rcp.y,-ood.y);
        const float z0 = fmaf(LZ[k],rcp.z,-ood.z), z1 = fmaf(HZ[k],rcp.z,-ood.z);
        const float tin
          = fmaxf(fmaxf(fminf(x0,x1),fminf(y0,y1)),fmaxf(fminf(z0,z1),0.f));
        const float tout
          = fminf(fminf(fmaxf(x0,x1),fmaxf(y0,y1)),fminf(fmaxf(z0,z1),tmax));
        dd[k] = (tin <= tout) ? tin : INF;
      }
      cswap(dd[0],rf[0],dd[1],rf[1]);
      cswap(dd[2],rf[2],dd[3],rf[3]);
      cswap(dd[0],rf[0],dd[2],rf[2]);
      cswap(dd[1],rf[1],dd[3],rf[3]);
      cswap(dd[1],rf[1],dd[2],rf[2]);
    }

    /*! triangles of one leaf, two at a time (loads first) */
    __device__ __forceinline__
    void leafTest(uint32_t ref, const float4 *triV, const vec3f &o, const vec3f &d,
                  Hit &h, int inst)
    {
      const uint32_t ofs = ref & ((1u << WideNode4::OFS_BITS)-1);
      const uint32_t cnt = (ref & ~WideNode4::LEAF) >> WideNode4::OFS_BITS;
      const float4 *tp = triV + 3*ofs;
      for (uint32_t i = 0; i < cnt; i += 2) {
        const float4 *q0 = tp + 3*i, *q1 = tp + 3*min(i+1,cnt-1);
        const float4 A0 = __ldg(q0), B0 = __ldg(q0+1), C0 = __ldg(q0+2);
        const float4 A1 = __ldg(q1), B1 = __ldg(q1+1), C1 = __ldg(q1+2);
        float t, u, v;
        if (intersectMTfast(A0,B0,C0,o,d,0.f,h.tmax,t,u,v))
        { h.tmax = t; h.prim = (int)(ofs+i); h.inst = inst; h.bary = vec2f(u,v); }
        if (i+1 < cnt && intersectMTfast(A1,B1,C1,o,d,0.f,h.tmax,t,u,v))
        { h.tmax = t; h.prim = (int)(ofs+i+1); h.inst = inst; h.bary = vec2f(u,v); }
      }
    }

    /*! depth-first walk of one bottom subtree from 'root'; nodes from
        shared memory (sbase = the subtree's first node, global swizzle
        kept) or from global memory */
    template<bool SMEM>
    __device__ __forceinline__
    void subtreeWalk(uint32_t root, const WideNode4 *wn, const uint4 *sbase,
                     uint32_t start, const float4 *triV,
                     const vec3f &o, const vec3f &d, const vec3f &rcp,
                     Hit &h, int inst, bool term)
    {
      const vec3f ood = o * rcp;
      const float INF = __int_as_float(0x7f800000);
      uint2 st[SDEP]; int sp = 0;
      uint32_t ref = root;
      while (true) {
        if (!(ref & WideNode4::LEAF)) {
          WideChildren wc;
          if (SMEM) {
            const uint4 *np = sbase + 8*(ref - start);
            const uint32_t x = ref & 7u;
            wc.lx = *(const float4 *)&np[0^x]; wc.ly = *(const float4 *)&np[1^x];
            wc.lz = *(const float4 *)&np[2^x]; wc.hx = *(const float4 *)&np[3^x];
            wc.hy = *(const float4 *)&np[4^x]; wc.hz = *(const float4 *)&np[5^x];
            wc.rr = np[6^x];
          } else
            wc = loadWide(wn,ref);
          float dd[4]; uint32_t rf[4];
          boxTest(wc,rcp,ood,h.tmax,dd,rf);
          if (dd[0] != INF) {
#pragma unroll
            for (int k = 3; k >= 1; k--)
              if (dd[k] != INF && sp < SDEP) st[sp++] = make_uint2(rf[k],__float_as_uint(dd[k]));
            ref = rf[0];
            continue;
          }
        } else {
          leafTest(ref,triV,o,d,h,inst);
          if (term && h.prim >= 0) return;
        }
        bool found = false;
        while (sp > 0) {
          const uint2 e = st[--sp];
          if (__uint_as_float(e.y) <= h.tmax) { ref = e.x; found = true; break; }
        }
        if (!found) return;
      }
    }

    template<typename Class>
    __global__ void __launch_bounds__(128) kTop(TraceInterface ti, State st)
    {
      const int i = blockIdx.x*blockDim.x + threadIdx.x;
      if (i >= (int)st.n) return;
      rtc::AccelHandle accel = 0; vec3f org, dir; float t0, t1; bool term; int rec;
      if (!Class::getRay(ti,i,accel,org,dir,t0,t1,term,rec)) {
        st.flags[i] = 2; st.npend[i] = 0; st.t1[i] = 0.f; st.bestPrim[i] = -1; return;
      }
      dir = fixDirT(dir);
      const InstanceGroup::DeviceRecord *model = (const InstanceGroup::DeviceRecord *)accel;
      Hit h; h.tmax = fminf(t1,3.402823466e38f); h.prim = -1; h.inst = -1; h.bary = vec2f(0.f);
      uint32_t pr[P], pi[P]; float pd[P]; int np = 0;
      if (model && model->instanceRecords) {
        const Node *tlas = model->bvh.nodes;
        const uint32_t *tprim = model->bvh.primIDs;
        const vec3f wrcp(1.f/dir.x,1.f/dir.y,1.f/dir.z), wood = org * wrcp;
        uint2 ts[TDEP]; int tsp = 0;
        uint64_t admin = loadAdmin(tlas,0); float adminT = 0.f;
        while (true) {
          bool popNext = true;
          if (countOf(admin) != 0) {
            // ---- instance: walk its BLAS's top region
            const uint32_t ofs = offsetOf(admin);
            const int id = tprim ? (int)tprim[ofs] : (int)ofs;
            const InstanceGroup::InstanceRecord *inst = model->instanceRecords + id;
            const GeomGroup::DeviceRecord &g = inst->group;
            const uint32_t topCount = g.tlTopCount;
            if (topCount == 0) {
              // whole BLAS is one bottom subtree
              if (np < P) { pr[np] = 0; pi[np] = id; pd[np] = adminT; np++; }
              else {
                vec3f o, d, rcp; objectRay(inst,org,dir,o,d,rcp);
                subtreeWalk<false>(0,(const WideNode4 *)g.wide4,0,0,g.triV,o,d,rcp,h,id,term);
              }
            } else {
              vec3f o, d, rcp; objectRay(inst,org,dir,o,d,rcp);
              const vec3f ood = o * rcp;
              const WideNode4 *wn = (const WideNode4 *)g.wide4;
              const float INF = __int_as_float(0x7f800000);
              uint2 bs[TDEP]; int bsp = 0;
              uint32_t ref = 0;
              while (true) {
                const WideChildren wc = loadWide(wn,ref);
                float dd[4]; uint32_t rf[4];
                boxTest(wc,rcp,ood,h.tmax,dd,rf);
                // near first: leaves now, bottom roots to the pending
                // list, top-region children to the stack (farthest deepest)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                  if (dd[k] == INF) continue;
                  const uint32_t r = rf[k];
                  if (r & WideNode4::LEAF) {
                    leafTest(r,g.triV,o,d,h,id);
                  } else if (r >= topCount) {
                    if (np < P) { pr[np] = r; pi[np] = id; pd[np] = dd[k]; np++; }
                    else subtreeWalk<false>(r,wn,0,0,g.triV,o,d,rcp,h,id,term);
                  }
                }
#pragma unroll
                for (int k = 3; k >= 0; k--)
                  if (dd[k] != INF && !(rf[k] & WideNode4::LEAF) && rf[k] < topCount && bsp < TDEP)
                    bs[bsp++] = make_uint2(rf[k],__float_as_uint(dd[k]));
                if (term && h.prim >= 0) break;
                bool found = false;
                while (bsp > 0) {
                  const uint2 e = bs[--bsp];
                  if (__uint_as_float(e.y) <= h.tmax) { ref = e.x; found = true; break; }
                }
                if (!found) break;
              }
            }
            if (term && h.prim >= 0) break;
          } else {
            // ---- TLAS inner node
            const uint32_t c = offsetOf(admin);
            const float4 *nq = (const float4 *)(tlas + c);
            const float4 a0 = __ldg(nq+0), a1 = __ldg(nq+1);
            const float4 b0 = __ldg(nq+2), b1 = __ldg(nq+3);
            float tinA, tinB;
            const bool hA = slab(a0,a1,wrcp,wood,0.f,h.tmax,tinA);
            const bool hB = slab(b0,b1,wrcp,wood,0.f,h.tmax,tinB);
            if (hA && hB) {
              const bool aFirst = tinA <= tinB;
              if (tsp < TDEP) ts[tsp++] = make_uint2(aFirst ? c+1 : c,
                                                    __float_as_uint(aFirst ? tinB : tinA));
              admin = adminOf(aFirst ? a1 : b1); adminT = aFirst ? tinA : tinB;
              popNext = false;
            } else if (hA) { admin = adminOf(a1); adminT = tinA; popNext = false; }
            else if (hB)   { admin = adminOf(b1); adminT = tinB; popNext = false; }
          }
          if (!popNext) continue;
          bool found = false;
          while (tsp > 0) {
            const uint2 e = ts[--tsp];
            if (__uint_as_float(e.y) <= h.tmax) {
              admin = loadAdmin(tlas,e.x); adminT = __uint_as_float(e.y); found = true; break;
            }
          }
          if (!found) break;
        }
      }
      // pending list: sorted by distance, culled against the closest hit
      for (int a = 1; a < np; a++)
        for (int b = a; b > 0 && pd[b-1] > pd[b]; b--) {
          const float tf = pd[b]; pd[b] = pd[b-1]; pd[b-1] = tf;
          uint32_t tu = pr[b]; pr[b] = pr[b-1]; pr[b-1] = tu;
          tu = pi[b]; pi[b] = pi[b-1]; pi[b-1] = tu;
        }
      while (np > 0 && pd[np-1] > h.tmax) np--;
      if (term && h.prim >= 0) np = 0;
      for (int k = 0; k < np; k++) {
        st.pRef[k*st.n+i] = pr[k]; st.pInst[k*st.n+i] = pi[k]; st.pDist[k*st.n+i] = pd[k];
      }
      st.t1[i] = t1; st.tmax[i] = h.tmax; st.bestPrim[i] = h.prim; st.bestInst[i] = h.inst;
      st.bu[i] = h.bary.x; st.bv[i] = h.bary.y;
      st.npend[i] = (uint8_t)np; st.cursor[i] = 0;
      st.flags[i] = (term ? 1 : 0) | (np == 0 ? 2 : 0);
    }

    /*! round: each live ray emits its nearest pending subtree in front of
        its closest hit; key = global subtree id, rank within it */
    template<typename Class>
    __global__ void kSelect(TraceInterface ti, State st)
    {
      const int i = blockIdx.x*blockDim.x + threadIdx.x;
      if (i >= (int)st.n) return;
      st.key[i] = ~0u;
      if (st.flags[i] & 2) return;
      const int c = st.cursor[i];
      if (c >= st.npend[i] || st.pDist[c*st.n+i] > st.tmax[i]) { st.flags[i] |= 2; return; }
      const InstanceGroup::DeviceRecord *model = worldOf<Class>(ti);
      const uint32_t inst = st.pInst[c*st.n+i];
      const uint32_t sid = model->instanceRecords[inst].group.tlSubOf[st.pRef[c*st.n+i]];
      st.key[i] = sid;
      st.rank[i] = atomicAdd(&st.hist[sid],1u);
    }
    static __global__ void kChunkCount(State st)
    {
      const uint32_t s = blockIdx.x*blockDim.x + threadIdx.x;
      if (s < st.numSub) st.nch[s] = (st.hist[s] + CH-1) / CH;
    }
    static __global__ void kChunkFill(State st)
    {
      const uint32_t s = blockIdx.x*blockDim.x + threadIdx.x;
      if (s >= st.numSub) return;
      const uint32_t n = st.hist[s], first = st.scan[s], c0 = st.chScan[s];
      for (uint32_t k = 0; k*CH < n; k++)
        st.chunks[c0+k] = make_uint4(s,first+k*CH,min((uint32_t)CH,n-k*CH),0);
      if (s == st.numSub-1) { *st.totalChunks = c0 + st.nch[s]; *st.chunkCounter = 0; }
    }
    static __global__ void kScatter(State st)
    {
      const int i = blockIdx.x*blockDim.x + threadIdx.x;
      if (i >= (int)st.n) return;
      const uint32_t k = st.key[i];
      if (k != ~0u) st.items[st.scan[k] + st.rank[i]] = i;
    }

    /*! persistent CTAs over the chunks, two-stage TMA ring of subtrees */
    template<typename Class>
    __global__ void __launch_bounds__(CH) kBottom(TraceInterface ti, State st)
    {
      extern __shared__ __align__(128) uint4 dynSmem[];
      uint4 (*stage)[T*8] = (uint4 (*)[T*8])dynSmem;    // [2][T*8], 2*T*128 bytes
      __shared__ alignas(8) uint64_t bar[2];
      __shared__ uint32_t chunkOf[2];
      const int tid = threadIdx.x;
      const bool leader = (__shfl_sync(~0u,tid >> 5,0) == 0) && cuda::ptx::elect_sync(~0u);
      if (tid == 0) {
        cuda::ptx::mbarrier_init(&bar[0],1); cuda::ptx::mbarrier_init(&bar[1],1);
        cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release,cuda::ptx::scope_cluster);
      }
      __syncthreads();
      const uint32_t total = *(volatile uint32_t *)st.totalChunks;
      auto load = [&](int s, uint32_t c) {
        // elected thread: grab chunk c's subtree into stage s
        const uint4 ch = st.chunks[c];
        const TreeletSub sub = st.subs[ch.x];
        const uint32_t bytes = sub.size * 128u;
        cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_release,cuda::ptx::scope_cta,
                                             cuda::ptx::space_shared,&bar[s],bytes);
        cuda::ptx::cp_async_bulk(cuda::ptx::space_cluster,cuda::ptx::space_global,
                                 &stage[s][0],(const WideNode4 *)sub.nodes + sub.start,
                                 bytes,&bar[s]);
      };
      if (leader) {
        const uint32_t c0 = atomicAdd(st.chunkCounter,1u);
        chunkOf[0] = c0;
        if (c0 < total) load(0,c0);
      }
      __syncthreads();
      const InstanceGroup::DeviceRecord *model = worldOf<Class>(ti);
      int s = 0; uint32_t parity = 0;
      while (true) {
        const uint32_t c = chunkOf[s];
        if (c >= total) break;
        // prefetch the next chunk's subtree into the other stage (freed at
        // the end of the previous iteration)
        if (leader) {
          const uint32_t c1 = atomicAdd(st.chunkCounter,1u);
          chunkOf[s^1] = c1;
          if (c1 < total) load(s^1,c1);
        }
        while (!cuda::ptx::mbarrier_try_wait_parity(&bar[s],(parity >> s) & 1u)) {}
        parity ^= 1u << s;
        const uint4 ch = st.chunks[c];
        if ((uint32_t)tid < ch.z) {
          const uint32_t ray = st.items[ch.y + tid];
          const TreeletSub sub = st.subs[ch.x];
          const int cur = st.cursor[ray];
          const uint32_t root = st.pRef[cur*st.n+ray];
          const int id = (int)st.pInst[cur*st.n+ray];
          rtc::AccelHandle a; vec3f org, dir; float t0, t1; bool term; int rec;
          Class::getRay(ti,ray,a,org,dir,t0,t1,term,rec);
          dir = fixDirT(dir);
          const InstanceGroup::InstanceRecord *inst = model->instanceRecords + id;
          vec3f o, d, rcp; objectRay(inst,org,dir,o,d,rcp);
          Hit h; h.tmax = st.tmax[ray]; h.prim = st.bestPrim[ray]; h.inst = st.bestInst[ray];
          h.bary = vec2f(st.bu[ray],st.bv[ray]);
          const int before = h.prim; const float tBefore = h.tmax;
          subtreeWalk<true>(root,(const WideNode4 *)sub.nodes,&stage[s][0],sub.start,
                            inst->group.triV,o,d,rcp,h,id,term);
          if (h.tmax < tBefore || h.prim != before) {
            st.tmax[ray] = h.tmax; st.bestPrim[ray] = h.prim; st.bestInst[ray] = h.inst;
            st.bu[ray] = h.bary.x; st.bv[ray] = h.bary.y;
          }
          st.cursor[ray] = (uint8_t)(cur+1);
          if (term && h.prim >= 0) st.flags[ray] |= 2;
        }
        // all reads of stage s done before the TMA that reuses it
        __syncthreads();
        cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
        s ^= 1;
      }
    }

    /*! after the rounds: remaining pending subtrees with plain loads */
    template<typename Class>
    __global__ void kRest(TraceInterface ti, State st)
    {
      const int i = blockIdx.x*blockDim.x + threadIdx.x;
      if (i >= (int)st.n || (st.flags[i] & 2)) return;
      rtc::AccelHandle a; vec3f org, dir; float t0, t1; bool term; int rec;
      Class::getRay(ti,i,a,org,dir,t0,t1,term,rec);
      const InstanceGroup::DeviceRecord *model = (const InstanceGroup::DeviceRecord *)a;
      dir = fixDirT(dir);
      Hit h; h.tmax = st.tmax[i]; h.prim = st.bestPrim[i]; h.inst = st.bestInst[i];
      h.bary = vec2f(st.bu[i],st.bv[i]);
      for (int c = st.cursor[i]; c < st.npend[i]; c++) {
        if (st.pDist[c*st.n+i] > h.tmax) break;
        const int id = (int)st.pInst[c*st.n+i];
        const InstanceGroup::InstanceRecord *inst = model->instanceRecords + id;
        vec3f o, d, rcp; objectRay(inst,org,dir,o,d,rcp);
        subtreeWalk<false>(st.pRef[c*st.n+i],(const WideNode4 *)inst->group.wide4,0,0,
                           inst->group.triV,o,d,rcp,h,id,term);
        if (term && h.prim >= 0) break;
      }
      st.tmax[i] = h.tmax; st.bestPrim[i] = h.prim; st.bestInst[i] = h.inst;
      st.bu[i] = h.bary.x; st.bv[i] = h.bary.y;
    }

    template<typename Class>
    __global__ void kFinish(TraceInterface ti, State st)
    {
      const int i = blockIdx.x*blockDim.x + threadIdx.x;
      if (i >= (int)st.n) return;
      rtc::AccelHandle a; vec3f org, dir; float t0, t1; bool term; int rec;
      if (!Class::getRay(ti,i,a,org,dir,t0,t1,term,rec)) return;
      const InstanceGroup::DeviceRecord *model = (const InstanceGroup::DeviceRecord *)a;
      TraceInterface::HitRecord h;
      h.primID = -1; h.geomID = 0; h.instID = -1; h.tMax = st.t1[i];
      h.triangleBarycentrics = vec2f(0.f);
      const int bp = st.bestPrim[i];
      if (bp >= 0) {
        const int bi = st.bestInst[i];
        const GeomGroup::Prim prim = model->instanceRecords[bi].group.prims[bp];
        h.primID = prim.primID; h.geomID = prim.geomID; h.instID = bi;
        h.tMax = st.tmax[i];
        h.triangleBarycentrics = vec2f(st.bu[i],st.bv[i]);
      }
      ti.hitRecords[rec] = h;
    }

    inline bool enabled()
    {
      static int e = -1;
      if (e < 0) { const char *v = getenv("BARNEY_TREELET"); e = v ? atoi(v) : 1; }
      return e != 0 && !treeletSubs().empty();
    }

    /*! host: one m3 launch over n queue slots */
    template<typename Class, typename Dev>
    void launch(Dev *device, size_t n, TraceInterface ti)
    {
      static State st = {};
      static size_t cap = 0; static uint32_t subCap = 0;
      static void *scanTmp = 0; static size_t scanBytes = 0;
      static TreeletSub *dSubs = 0;
      auto &subs = treeletSubs();
      const uint32_t numSub = (uint32_t)subs.size();
      cudaStream_t s = device->stream;
      if (n > cap) {
        cap = n;
        cudaFree(st.t1); cudaFree(st.tmax); cudaFree(st.bu); cudaFree(st.bv);
        cudaFree(st.bestPrim); cudaFree(st.bestInst); cudaFree(st.npend); cudaFree(st.cursor);
        cudaFree(st.flags); cudaFree(st.pRef); cudaFree(st.pInst); cudaFree(st.pDist);
        cudaFree(st.key); cudaFree(st.rank); cudaFree(st.items); cudaFree(st.chunks);
        cudaMalloc(&st.t1,cap*4); cudaMalloc(&st.tmax,cap*4); cudaMalloc(&st.bu,cap*4);
        cudaMalloc(&st.bv,cap*4); cudaMalloc(&st.bestPrim,cap*4); cudaMalloc(&st.bestInst,cap*4);
        cudaMalloc(&st.npend,cap); cudaMalloc(&st.cursor,cap); cudaMalloc(&st.flags,cap);
        cudaMalloc(&st.pRef,cap*P*4); cudaMalloc(&st.pInst,cap*P*4); cudaMalloc(&st.pDist,cap*P*4);
        cudaMalloc(&st.key,cap*4); cudaMalloc(&st.rank,cap*4); cudaMalloc(&st.items,cap*4);
        cudaMalloc(&st.chunks,(cap/CH + numSub + 1)*sizeof(uint4));
      }
      if (numSub > subCap || treeletSubsDirty()) {
        if (numSub > subCap) {
          subCap = numSub;
          cudaFree(st.hist); cudaFree(st.scan); cudaFree(st.nch); cudaFree(st.chScan);
          cudaFree(dSubs); cudaFree(st.chunkCounter); cudaFree(st.chunks);
          cudaMalloc(&st.hist,subCap*4); cudaMalloc(&st.scan,subCap*4);
          cudaMalloc(&st.nch,subCap*4); cudaMalloc(&st.chScan,subCap*4);
          cudaMalloc(&dSubs,subCap*sizeof(TreeletSub));
          cudaMalloc(&st.chunkCounter,8); st.totalChunks = st.chunkCounter + 1;
          cudaMalloc(&st.chunks,(cap/CH + subCap + 1)*sizeof(uint4));
          scanBytes = 0;
          cub::DeviceScan::ExclusiveSum(nullptr,scanBytes,st.hist,st.scan,(int)subCap);
          cudaFree(scanTmp); cudaMalloc(&scanTmp,scanBytes);
        }
        cudaMemcpy(dSubs,subs.data(),numSub*sizeof(TreeletSub),cudaMemcpyHostToDevice);
        treeletSubsDirty() = false;
      }
      st.n = (uint32_t)n; st.numSub = numSub; st.subs = dSubs;
      static int ctas = 0;
      if (!ctas) {
        int dev, sms, per = 0; cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
        cudaFuncSetAttribute(kBottom<Class>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*T*128);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,kBottom<Class>,CH,2*T*128);
        ctas = sms * std::max(per,1);
      }
      const unsigned nb = (unsigned)((n + 127) / 128);
      kTop<Class><<<nb,128,0,s>>>(ti,st);
      for (int r = 0; r < BARNEY_TRI_TREELET_ROUNDS; r++) {
        cudaMemsetAsync(st.hist,0,numSub*4,s);
        kSelect<Class><<<nb,128,0,s>>>(ti,st);
        size_t b = scanBytes;
        cub::DeviceScan::ExclusiveSum(scanTmp,b,st.hist,st.scan,(int)numSub,s);
        kChunkCount<<<(numSub+127)/128,128,0,s>>>(st);
        b = scanBytes;
        cub::DeviceScan::ExclusiveSum(scanTmp,b,st.nch,st.chScan,(int)numSub,s);
        kChunkFill<<<(numSub+127)/128,128,0,s>>>(st);
        kScatter<<<nb,128,0,s>>>(st);
        kBottom<Class><<<ctas,CH,2*T*128,s>>>(ti,st);
      }
      kRest<Class><<<nb,128,0,s>>>(ti,st);
      kFinish<Class><<<nb,128,0,s>>>(ti,st);
    }
  }
}
#else
namespace tri {
  namespace treelet {
    inline bool enabled() { return false; }
    template<typename Class, typename Dev>
    void launch(Dev *, size_t, TraceInterface) {}
  }
}
#endif
