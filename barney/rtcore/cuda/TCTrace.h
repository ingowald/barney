// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* Tensor-core trace kernel (split trace mode 6).

   One warp traces 32 consecutive rays of the queue as a packet:
   warp-uniform packet traversal of the instance BVH, then, per instance,
   of that triangle group's cluster BVH (ClusterBLAS.h). At a cluster the
   leaf test runs on tensor cores: per group of 8 triangles and 16 rays,
   three mma.m16n8k8 (one per edge) produce all ray x edge Plucker side
   values in FP16 x FP16 -> FP32; a conservative margin turns the
   sign test into a superset filter, and the few candidates are refined
   with the exact FP32 ray/triangle test the other trace kernels use.

   Output: the same per-ray HitRecord as the traverse-only kernels, so the
   existing resolve kernel (mode 2) shades the hits. */
#pragma once

#include "rtcore/cuda/ClusterBLAS.h"
#include "rtcore/cuda/Group.h"
#include "rtcore/cuda/Geom.h"
#include <cuda_fp16.h>
#include <cuBQL/queries/triangleData/Triangle.h>
#include <cuBQL/queries/triangleData/math/rayTriangleIntersections.h>

namespace BARNEY_NS {
  namespace rtc {
    namespace tc {

      enum { WARPS = 4, STACK = 64 };


      struct WarpSmem {
        /*! A-operand rows: 8 halves per ray */
        uint32_t           rowbuf[32][4];
        /*! per row: Plucker margin (cluster eps + distance term) */
        float              rowEps[32];
        /*! per ray: (t bits << 32) | slot in the current group */
        unsigned long long best[32];
        /*! per ray, current instance's object space; w = tmin */
        float4             objO[32];
        float4             objD[32];
        uint32_t           tlasStack[STACK];
        uint32_t           blasStack[STACK];
      };

#if RTC_DEVICE_CODE
      inline __device__ uint32_t packRow(float lo, float hi)
      {
        __half2 h = __floats2half2_rn(lo,hi);
        return *(uint32_t *)&h;
      }

      inline __device__ void mma16x8x8(float (&d)[4],
                                       uint32_t a0, uint32_t a1, uint32_t b0)
      {
        asm volatile
          ("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
           "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
           : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
           : "r"(a0), "r"(a1), "r"(b0), "f"(0.f));
      }

      inline __device__ float tOf(unsigned long long b)
      { return __uint_as_float((uint32_t)(b >> 32)); }

      inline __device__ vec3f safeRcp(vec3f d)
      {
        auto r = [](float x)
          { return 1.f/(fabsf(x) < 1e-20f ? copysignf(1e-20f,x) : x); };
        return vec3f(r(d.x),r(d.y),r(d.z));
      }

      inline __device__ bool slab(const cuBQL::box3f &b,
                                  const vec3f o, const vec3f rd,
                                  float tmin, float tmax, float &tnear)
      {
        const float tx0 = (b.lower.x-o.x)*rd.x, tx1 = (b.upper.x-o.x)*rd.x;
        const float ty0 = (b.lower.y-o.y)*rd.y, ty1 = (b.upper.y-o.y)*rd.y;
        const float tz0 = (b.lower.z-o.z)*rd.z, tz1 = (b.upper.z-o.z)*rd.z;
        const float tn = fmaxf(fmaxf(fminf(tx0,tx1),fminf(ty0,ty1)),
                               fmaxf(fminf(tz0,tz1),tmin));
        const float tf = fminf(fminf(fmaxf(tx0,tx1),fmaxf(ty0,ty1)),
                               fminf(fmaxf(tz0,tz1),tmax));
        tnear = tn;
        return tn <= tf;
      }

      /*! the exact test of the other trace kernels (cuBQL) */
      inline __device__ bool exactTri(const vec3f o, const vec3f d,
                                      float tmin, float tmax,
                                      const float4 a, const float4 b,
                                      const float4 c,
                                      float &t, float &u, float &v)
      {
        ::cuBQL::ray3f ray((const cuBQL::vec3f&)o,(const cuBQL::vec3f&)d,
                           tmin,tmax);
        cuBQL::triangle_t<float> tri;
        tri.a = cuBQL::vec3f(a.x,a.y,a.z);
        tri.b = cuBQL::vec3f(b.x,b.y,b.z);
        tri.c = cuBQL::vec3f(c.x,c.y,c.z);
        cuBQL::RayTriangleIntersection_t<float> isec;
        if (!isec.compute(ray,tri,false)) return false;
        t = isec.t; u = isec.u; v = isec.v;
        return true;
      }

      /*! warp-uniform packet traversal of a cuBQL binary BVH: a node is
          visited if any active lane's ray hits it; children are ordered
          by majority vote. leaf(node,mask) may shrink 'tmax'. */
      template<typename LeafFn>
      inline __device__
      void packetTraverse(const cuBQL::bvh3f::Node *nodes,
                          uint32_t *stack,
                          const bool active,
                          const vec3f o, const vec3f rd,
                          const float tmin, const float &tmax,
                          const LeafFn &leaf)
      {
        int sp = 0;
        uint32_t nodeID = 0;
        while (true) {
          const cuBQL::bvh3f::Node node = nodes[nodeID];
          float tn;
          const bool h = active && slab(node.bounds,o,rd,tmin,tmax,tn);
          const uint32_t mask = __ballot_sync(0xffffffffu,h);
          if (mask) {
            if (node.admin.count == 0) {
              const uint32_t c0 = (uint32_t)node.admin.offset, c1 = c0+1;
              const cuBQL::bvh3f::Node n0 = nodes[c0], n1 = nodes[c1];
              float t0 = INFINITY, t1 = INFINITY;
              if (h) {
                if (!slab(n0.bounds,o,rd,tmin,tmax,t0)) t0 = INFINITY;
                if (!slab(n1.bounds,o,rd,tmin,tmax,t1)) t1 = INFINITY;
              }
              const uint32_t m0 = __ballot_sync(0xffffffffu,t0 < INFINITY);
              const uint32_t m1 = __ballot_sync(0xffffffffu,t1 < INFINITY);
              if (m0 && m1) {
                const uint32_t first1 = __ballot_sync(0xffffffffu,t1 < t0);
                const bool near1 = __popc(first1)*2 > __popc(m0|m1);
                stack[sp++] = near1 ? c0 : c1;
                nodeID = near1 ? c1 : c0;
                continue;
              } else if (m0|m1) {
                nodeID = m0 ? c0 : c1;
                continue;
              }
            } else {
              leaf(node,mask);
            }
          }
          if (sp == 0) break;
          nodeID = stack[--sp];
        }
      }

      /*! one cluster vs the warp's rays (lanes in 'mask'), on tensor
          cores; candidates refined exactly, winners via atomicMin on
          (t, slot) in shared memory */
      inline __device__
      void clusterTest(const ClusterBLAS &cb, int cid, uint32_t mask,
                       int lane, const vec3f objOrg, const vec3f objDirN,
                       WarpSmem &sm)
      {
        const ClusterHeader hdr = cb.headers[cid];
        if ((mask >> lane) & 1) {
          const vec3f ol = (objOrg - hdr.center) * hdr.scale;
          const vec3f m = cross(ol,objDirN);
          sm.rowEps[lane] = hdr.eps + hdr.epsPerDist * length(ol);
          sm.rowbuf[lane][0] = packRow(objDirN.x,objDirN.y);
          sm.rowbuf[lane][1] = packRow(objDirN.z,m.x);
          sm.rowbuf[lane][2] = packRow(m.y,m.z);
          sm.rowbuf[lane][3] = packRow(1.f,0.f);  // bias: padding misses
        } else {
          sm.rowbuf[lane][0] = 0u;
          sm.rowbuf[lane][1] = 0u;
          sm.rowbuf[lane][2] = 0u;
          sm.rowbuf[lane][3] = packRow(0.f,1.f);  // inactive row misses
          sm.rowEps[lane] = hdr.eps;
        }
        __syncwarp();
        const int g = lane >> 2, t = lane & 3;
        const uint32_t a00 = sm.rowbuf[g][t],    a01 = sm.rowbuf[g+8][t];
        const uint32_t a10 = sm.rowbuf[g+16][t], a11 = sm.rowbuf[g+24][t];
        const bool doM0 = (mask & 0x0000ffffu) != 0;
        const bool doM1 = (mask & 0xffff0000u) != 0;
        // margins of this thread's accumulator rows (g, g+8, g+16, g+24)
        const float e00 = sm.rowEps[g],    e01 = sm.rowEps[g+8];
        const float e10 = sm.rowEps[g+16], e11 = sm.rowEps[g+24];
        const uint32_t *frag = cb.frag + (size_t)cid*CLUSTER_GROUPS*96 + lane;

        unsigned long long cand = 0ull;
        const int numGroups = (hdr.numTris + 7) / 8;
        for (int j = 0; j < numGroups; j++) {
          const uint32_t b0 = __ldg(frag + j*96 +  0);
          const uint32_t b1 = __ldg(frag + j*96 + 32);
          const uint32_t b2 = __ldg(frag + j*96 + 64);
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            if (mt == 0 ? !doM0 : !doM1) continue;
            const uint32_t x0 = mt ? a10 : a00, x1 = mt ? a11 : a01;
            float s0[4], s1[4], s2[4];
            mma16x8x8(s0,x0,x1,b0);
            mma16x8x8(s1,x0,x1,b1);
            mma16x8x8(s2,x0,x1,b2);
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const float eps
                = mt ? ((i >> 1) ? e11 : e10) : ((i >> 1) ? e01 : e00);
              const float mn = fminf(fminf(s0[i],s1[i]),s2[i]);
              const float mx = fmaxf(fmaxf(s0[i],s1[i]),s2[i]);
              const bool c = (mn > -eps) | (mx < eps);
              cand |= (unsigned long long)c << (j*8 + mt*4 + i);
            }
          }
        }
        while (cand) {
          const int b = __ffsll((long long)cand) - 1;
          cand &= cand - 1;
          const int j = b >> 3, mt = (b >> 2) & 1, i = b & 3;
          const int row  = g + 8*(i >> 1) + 16*mt;
          const int slot = hdr.slotOfs + j*8 + 2*t + (i & 1);
          const float4 o4 = sm.objO[row], d4 = sm.objD[row];
          const float tcur = tOf(sm.best[row]);
          float th, u, v;
          if (exactTri(vec3f(o4.x,o4.y,o4.z),vec3f(d4.x,d4.y,d4.z),
                       o4.w,tcur,
                       cb.triV[slot*3+0],cb.triV[slot*3+1],cb.triV[slot*3+2],
                       th,u,v))
            atomicMin(&sm.best[row],
                      ((unsigned long long)__float_as_uint(th) << 32)
                      | (uint32_t)slot);
        }
        __syncwarp();
      }

      /*! the mode-6 kernel body; Class::getRay supplies each lane's ray */
      template<typename Class>
      inline __device__ void traceKernel(TraceInterface &ti)
      {
        __shared__ WarpSmem smem[WARPS];
        const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
        WarpSmem &sm = smem[warp];
        const int rayID = blockIdx.x*blockDim.x + threadIdx.x;

        AccelHandle accel = 0;
        vec3f org(0.f), dir(1.f,0.f,0.f);
        float t0 = 0.f, t1 = -1.f;
        bool terminateOnHit = false;
        int recIdx = -1;
        const bool valid
          = Class::getRay(ti,rayID,accel,org,dir,t0,t1,terminateOnHit,recIdx);
        // same direction fix-up as TraceInterface::traceRayT
        if (fabsf(dir.x) < 1e-6f) dir.x = 1e-6f;
        if (fabsf(dir.y) < 1e-6f) dir.y = 1e-6f;
        if (fabsf(dir.z) < 1e-6f) dir.z = 1e-6f;

        TraceInterface::HitRecord rec;
        rec.primID = -1;
        rec.geomID = 0;
        rec.instID = -1;
        rec.tMax   = t1;
        rec.triangleBarycentrics = vec2f(0.f);

        InstanceGroup::DeviceRecord *model
          = (InstanceGroup::DeviceRecord *)accel;
        if (model && model->instanceRecords) {
          const bool alive = valid;
          sm.best[lane]
            = ((unsigned long long)__float_as_uint(alive ? t1 : 0.f) << 32)
            | 0xffffffffu;
          float tmaxWorld = alive ? t1 : -1.f;
          const vec3f rdWorld = safeRcp(dir);
          __syncwarp();

          auto instanceLeaf = [&](const cuBQL::bvh3f::Node &tlasLeaf,
                                  uint32_t instMask)
          {
            for (int k = 0; k < (int)tlasLeaf.admin.count; k++) {
              const int instID
                = (int)model->bvh.primIDs[tlasLeaf.admin.offset + k];
              const InstanceGroup::InstanceRecord &inst
                = model->instanceRecords[instID];
              const ClusterBLAS &cb = inst.group.clusters;
              if (!cb.nodes) continue; // host never selects mode 6 then
              const bool in = alive && ((instMask >> lane) & 1);
              const vec3f oo = xfmPoint(inst.worldToObjectXfm,org);
              const vec3f od = xfmVector(inst.worldToObjectXfm,dir);
              sm.objO[lane] = make_float4(oo.x,oo.y,oo.z,t0);
              sm.objD[lane] = make_float4(od.x,od.y,od.z,0.f);
              const float tBefore = tOf(sm.best[lane]);
              float tmaxObj = in ? tBefore : -1.f;
              const vec3f odn = normalize(od);
              const vec3f rdObj = safeRcp(od);
              __syncwarp();
              packetTraverse
                (cb.nodes,sm.blasStack,in,oo,rdObj,t0,tmaxObj,
                 [&](const cuBQL::bvh3f::Node &leaf, uint32_t leafMask)
                 {
                   clusterTest(cb,(int)leaf.admin.offset,leafMask,lane,
                               oo,odn,sm);
                   const float tb = tOf(sm.best[lane]);
                   // occlusion-only rays leave the packet at their first hit
                   tmaxObj = (!in || (terminateOnHit && tb < tBefore))
                     ? -1.f : tb;
                 });
              __syncwarp();
              const unsigned long long b = sm.best[lane];
              if (in && tOf(b) < tBefore) {
                // this instance holds the closest hit so far: record it,
                // with barycentrics from the same exact test
                const int slot = (int)(uint32_t)b;
                float th, u, v;
                exactTri(oo,od,t0,INFINITY,
                         cb.triV[slot*3+0],cb.triV[slot*3+1],cb.triV[slot*3+2],
                         th,u,v);
                const int2 gp = cb.slotPrim[slot];
                rec.geomID = gp.x;
                rec.primID = gp.y;
                rec.instID = instID;
                rec.tMax   = tOf(b);
                rec.triangleBarycentrics = vec2f(u,v);
              }
              tmaxWorld
                = (!alive || (terminateOnHit && rec.primID >= 0))
                ? -1.f : tOf(sm.best[lane]);
            }
          };
          packetTraverse(model->bvh.nodes,sm.tlasStack,alive,org,rdWorld,
                         t0,tmaxWorld,instanceLeaf);
        }
        if (valid) ti.hitRecords[recIdx] = rec;
      }
#endif

    }
  }
}
