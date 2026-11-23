// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! w13c: insertion-based optimization of the binary triangle BLAS
    (Bittner, Hapala, Havran 2013, "Fast insertion-based optimization of
    bounding volume hierarchies"), run on the host before the DFS prim
    renumbering and the 4-wide collapse. Per iteration the inner nodes
    with the largest inefficiency M = A(N) * A(N)/min(A(L),A(R)) *
    2A(N)/(A(L)+A(R)) are taken (a fraction of all nodes) and each is
    moved: N is cut out together with its parent P (the sibling takes
    P's place, ancestors refit), then the position X minimizing the
    increase of the inner-area sum is found by branch and bound from the
    root (induced cost of X = area growth of X's ancestors; lower bound
    for X's subtree = induced(X) + growth(X) + A(N)), and N is put back
    as the sibling of X under a new inner node. The leaf set never
    changes, so the binary SAH changes only through the inner areas and
    never gets worse (the old place is a candidate).

    cuBQL layout: root in slot 0, slot 1 unused, the children of an
    inner node in the pair (offset, offset+1). The removal frees the pair
    of N and its sibling (the sibling's record is copied into P's slot)
    and the insertion reuses exactly that pair (N's record and X's
    record), so the node array keeps its size and has no holes.

    Env: BN_W13C_RI = iterations (0 off), BN_W13C_RIFRAC = fraction of
    nodes per iteration (default 0.01), BN_W13C_RIBUDGET = seconds of
    host time (default 30), BN_W13C_RIALL=1 = all nodes (leaves too) by
    decreasing area as candidates, BN_W13C_RIFILT (default 1): the
    branch and bound of every candidate first runs read-only in parallel
    host threads on the tree as it is at the start of the iteration, and
    only the candidates that would move are then moved sequentially
    (about 4% of them: ~10x faster, slightly different result as moves
    enabled by earlier moves of the same iteration wait for the next one),
    BN_W13C_RIPAR=T: parallel mode (host
    threads): every maximal subtree of at most T nodes is optimized on
    its own (search and moves confined to it, so subtrees are
    independent), then the nodes above them sequentially with the global
    search (BN_W13C_RIGLOB=f: instead all inner nodes of at least f x
    the root area); BN_W13C_RISTOP = stop when an iteration gains
    less than this relative SAH (default 0.001). */

#pragma once

#include <vector>
#include <queue>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <atomic>

namespace BARNEY_NS {
  namespace rtc {

      struct W13cRI {
        typedef cuBQL::bvh3f::Node BNode;
        std::vector<BNode> nd;
        std::vector<uint32_t> par;
        static inline float ha(const cuBQL::box3f &b)
        {
          const float dx = b.upper.x-b.lower.x, dy = b.upper.y-b.lower.y,
            dz = b.upper.z-b.lower.z;
          return dx*dy+dy*dz+dz*dx;
        }
        static inline cuBQL::box3f un(const cuBQL::box3f &a, const cuBQL::box3f &b)
        {
          cuBQL::box3f r;
          r.lower.x = std::min(a.lower.x,b.lower.x);
          r.lower.y = std::min(a.lower.y,b.lower.y);
          r.lower.z = std::min(a.lower.z,b.lower.z);
          r.upper.x = std::max(a.upper.x,b.upper.x);
          r.upper.y = std::max(a.upper.y,b.upper.y);
          r.upper.z = std::max(a.upper.z,b.upper.z);
          return r;
        }
        float logBig = 0.f; int logLCA = 0, logLCAprint = 0; size_t lcaMoves = 0;
        inline bool inner(uint32_t n) const { return nd[n].admin.count == 0; }
        inline uint32_t c0(uint32_t n) const { return (uint32_t)nd[n].admin.offset; }
        void setPar(uint32_t n)
        {
          if (!inner(n)) return;
          par[c0(n)] = n; par[c0(n)+1] = n;
        }
        /*! refit from n up to and including r (r = 0: the root) */
        void refitUp(uint32_t n, uint32_t r)
        {
          while (n != 0xffffffffu) {
            if (inner(n)) {
              const cuBQL::box3f b = un(nd[c0(n)].bounds,nd[c0(n)+1].bounds);
              nd[n].bounds = b;
            }
            if (n == r) break;
            n = par[n];
          }
        }
        double innerSum() const
        {
          double s = 0.;
          for (size_t i = 0; i < nd.size(); i++)
            if (i != 1 && nd[i].admin.count == 0) s += ha(nd[i].bounds);
          return s;
        }

        struct QE { float ci; uint32_t n; };

        /*! read-only: would reinsert(N,0) move N? The same branch and
            bound, on the current tree seen with N cut out (P's slot shows
            S, P's ancestors show their boxes without N). Safe to run
            concurrently while nothing writes. */
        bool promising(uint32_t N, std::vector<QE> &qbuf) const
        {
          const uint32_t P = par[N];
          if (P == 0xffffffffu) return false;
          const uint32_t base = c0(P);
          const uint32_t S = (N == base) ? base+1 : base;
          const cuBQL::box3f bN = nd[N].bounds;
          const float AN = ha(bN);
          uint32_t chain[128]; cuBQL::box3f cb[128]; int nc = 0;
          {
            cuBQL::box3f b = nd[S].bounds; uint32_t c = P;
            for (uint32_t a = par[P]; a != 0xffffffffu && nc < 128; a = par[a]) {
              const uint32_t o = (c0(a) == c) ? c0(a)+1 : c0(a);
              b = un(b,nd[o].bounds);
              chain[nc] = a; cb[nc] = b; nc++;
              c = a;
            }
            if (nc >= 128) return false;
          }
          auto box = [&](uint32_t n) -> cuBQL::box3f {
            if (n == P) return nd[S].bounds;
            for (int k = 0; k < nc; k++) if (chain[k] == n) return cb[k];
            return nd[n].bounds;
          };
          float best = 3.4e38f; uint32_t bestX = 0xffffffffu;
          auto cmp = [](const QE &a, const QE &b) { return a.ci > b.ci; };
          qbuf.clear();
          qbuf.push_back({0.f,0u});
          while (!qbuf.empty()) {
            std::pop_heap(qbuf.begin(),qbuf.end(),cmp);
            const QE e = qbuf.back(); qbuf.pop_back();
            if (e.ci + AN >= best) break;
            const cuBQL::box3f bx = box(e.n);
            const float aU = ha(un(bx,bN));
            const float cd = e.ci + aU;
            if (cd < best) { best = cd; bestX = e.n; }
            const uint32_t m = (e.n == P) ? S : e.n;
            if (inner(m)) {
              const float cc = e.ci + aU - ha(bx);
              if (cc + AN < best) {
                qbuf.push_back({cc,c0(m)});
                std::push_heap(qbuf.begin(),qbuf.end(),cmp);
                qbuf.push_back({cc,c0(m)+1});
                std::push_heap(qbuf.begin(),qbuf.end(),cmp);
              }
            }
          }
          return bestX != P && bestX != 0xffffffffu;
        }

        /*! moves subtree N within the subtree of r (r = 0: anywhere);
            N must be a proper descendant of r. Touches only slots of r's
            subtree (r's own bounds end up unchanged), so disjoint
            subtrees can be processed concurrently. Returns true if N
            moved. */
        bool reinsert(uint32_t N, uint32_t r, std::vector<QE> &qbuf)
        {
          const uint32_t P = par[N];
          if (P == 0xffffffffu || N == r) return false;
          const uint32_t base = c0(P);
          const uint32_t S = (N == base) ? base+1 : base;
          const BNode recN = nd[N];
          const float AN = ha(recN.bounds);
          // cut out: S's record into P's slot
          nd[P] = nd[S];
          setPar(P);
          refitUp(P,r);
          // branch and bound from the root
          float best = 3.4e38f; uint32_t bestX = 0xffffffffu;
          auto cmp = [](const QE &a, const QE &b) { return a.ci > b.ci; };
          qbuf.clear();
          qbuf.push_back({0.f,r});
          while (!qbuf.empty()) {
            std::pop_heap(qbuf.begin(),qbuf.end(),cmp);
            const QE e = qbuf.back(); qbuf.pop_back();
            if (e.ci + AN >= best) break;
            const float aU = ha(un(nd[e.n].bounds,recN.bounds));
            const float cd = e.ci + aU;
            if (cd < best) { best = cd; bestX = e.n; }
            if (inner(e.n)) {
              const float cc = e.ci + aU - ha(nd[e.n].bounds);
              if (cc + AN < best) {
                qbuf.push_back({cc,c0(e.n)});
                std::push_heap(qbuf.begin(),qbuf.end(),cmp);
                qbuf.push_back({cc,c0(e.n)+1});
                std::push_heap(qbuf.begin(),qbuf.end(),cmp);
              }
            }
          }
          // insert as the sibling of X in the freed pair
          const uint32_t X = bestX;
          // N back at its old side when it returns to its old place
          const uint32_t sN = (X == P && N == base+1) ? base+1 : base;
          nd[sN] = recN;
          nd[sN == base ? base+1 : base] = nd[X];
          par[base] = X; par[base+1] = X;
          setPar(base); setPar(base+1);
          BNode in = recN; in.bounds = un(recN.bounds,nd[sN == base ? base+1 : base].bounds);
          in.admin.offset = base; in.admin.count = 0;
          nd[X] = in;
          refitUp(X,r);
          if (logLCA > 0 && X != P) {
            // depth of the lowest common ancestor of the old and new place
            uint32_t anc[256]; int na = 0;
            for (uint32_t a = P; a != 0xffffffffu && na < 256; a = par[a]) anc[na++] = a;
            int dl = -1, dX = 0;
            for (uint32_t a = X; a != 0xffffffffu; a = par[a], dX++) {
              for (int k = 0; k < na; k++) if (anc[k] == a) { dl = na-1-k; break; }
              if (dl >= 0) break;
            }
            if (dl >= 0 && dl < logLCA) {
              lcaMoves++;
              if (logLCAprint)
                printf("#w13c: lca move: lca depth %d, A(N) %.4g (count %d), P depth %d\n",
                       dl,AN,(int)recN.admin.count,na-1);
            }
          }
          if (logBig > 0.f && AN > logBig && X != P) {
            int dP = 0, dX = 0;
            for (uint32_t a = P; par[a] != 0xffffffffu; a = par[a]) dP++;
            for (uint32_t a = X; par[a] != 0xffffffffu; a = par[a]) dX++;
            printf("#w13c: big move: A(N) %.4g count %d, from depth %d (A(S) %.4g) to depth %d (A(X) %.4g), cost %.4g\n",
                   AN,(int)recN.admin.count,dP,ha(nd[P].bounds),dX,
                   ha(nd[sN == base ? base+1 : base].bounds),best);
          }
          return X != P; // P's slot holds S again: same tree
        }
      };

      inline float w13cM(const W13cRI &R, uint32_t i, bool all)
      {
        const float A = W13cRI::ha(R.nd[i].bounds);
        if (all || !R.inner(i)) return A;
        const float a0 = W13cRI::ha(R.nd[R.c0(i)].bounds),
          a1 = W13cRI::ha(R.nd[R.c0(i)+1].bounds);
        return A * (A/std::max(std::min(a0,a1),1e-30f))
          * (2.f*A/std::max(a0+a1,1e-30f));
      }

      /*! one parallel pass (see BN_W13C_RIPAR); returns the moves */
      inline size_t parPass(W13cRI &R, uint32_t T, float frac, bool all)
      {
        const uint32_t nn = (uint32_t)R.nd.size();
        // preorder from the root, subtree sizes bottom-up
        std::vector<uint32_t> order; order.reserve(nn);
        std::vector<uint32_t> st; st.push_back(0);
        while (!st.empty()) {
          const uint32_t n = st.back(); st.pop_back();
          order.push_back(n);
          if (R.inner(n)) { st.push_back(R.c0(n)+1); st.push_back(R.c0(n)); }
        }
        std::vector<uint32_t> size(nn,0);
        for (size_t i = order.size(); i-- > 0; ) {
          const uint32_t n = order[i];
          size[n] = 1 + (R.inner(n) ? size[R.c0(n)] + size[R.c0(n)+1] : 0);
        }
        std::vector<uint32_t> roots, top;
        for (uint32_t n : order) {
          const uint32_t p = R.par[n];
          if (size[n] <= T) { if (p != 0xffffffffu && size[p] > T) roots.push_back(n); }
          else if (n != 0 && R.inner(n)) top.push_back(n);
        }
        std::atomic<size_t> next(0), moved(0);
        auto work = [&]() {
          std::vector<W13cRI::QE> qbuf;
          std::vector<uint32_t> sub, lst;
          std::vector<std::pair<float,uint32_t>> cand;
          size_t mv = 0;
          while (true) {
            const size_t j = next++;
            if (j >= roots.size()) break;
            const uint32_t r = roots[j];
            if (!R.inner(r)) continue;
            cand.clear(); lst.clear(); lst.push_back(r);
            while (!lst.empty()) {
              const uint32_t n = lst.back(); lst.pop_back();
              if (n != r && (all || R.inner(n))) cand.push_back({w13cM(R,n,all),n});
              if (R.inner(n)) { lst.push_back(R.c0(n)); lst.push_back(R.c0(n)+1); }
            }
            size_t k = std::min(cand.size(),(size_t)std::ceil(frac*cand.size()));
            std::sort(cand.begin(),cand.end(),
                      [](const std::pair<float,uint32_t> &a,
                         const std::pair<float,uint32_t> &b)
                      { return a.first > b.first; });
            for (size_t c = 0; c < k; c++) {
              const uint32_t n = cand[c].second;
              if (!all && !R.inner(n)) continue;
              mv += R.reinsert(n,r,qbuf);
            }
          }
          moved += mv;
        };
        unsigned nt = std::max(1u,std::min(64u,std::thread::hardware_concurrency()));
        if (const char *e = getenv("BN_W13C_RITHREADS")) nt = std::max(1,atoi(e));
        std::vector<std::thread> th;
        for (unsigned t = 0; t < nt; t++) th.emplace_back(work);
        for (auto &t : th) t.join();
        // the nodes above the subtrees: global search, sequential
        std::vector<std::pair<float,uint32_t>> cand;
        float glob = 0.f;
        if (const char *e = getenv("BN_W13C_RIGLOB")) glob = (float)atof(e)*W13cRI::ha(R.nd[0].bounds);
        if (glob > 0.f) {
          for (uint32_t n : order)
            if (n != 0 && R.inner(n) && W13cRI::ha(R.nd[n].bounds) >= glob)
              cand.push_back({w13cM(R,n,false),n});
        } else
          for (uint32_t n : top) cand.push_back({w13cM(R,n,false),n});
        std::sort(cand.begin(),cand.end(),
                  [](const std::pair<float,uint32_t> &a,
                     const std::pair<float,uint32_t> &b)
                  { return a.first > b.first; });
        std::vector<W13cRI::QE> qbuf;
        size_t mv = 0;
        for (auto &c : cand)
          if (R.inner(c.second) && R.par[c.second] != 0xffffffffu)
            mv += R.reinsert(c.second,0,qbuf);
        if (getenv("BN_W13C_RIVERB"))
          printf("#w13c: parallel pass: %zu subtrees (T %u, %u threads), %zu top nodes, %zu global candidates, %zu + %zu moves\n",
                 roots.size(),T,nt,top.size(),cand.size(),(size_t)moved,mv);
        return moved + mv;
      }

      /*! returns host seconds spent (0: not run) */
      inline double w13cReinsert(cuBQL::bvh3f &bvh, int iters, cudaStream_t s)
      {
        const int mirror = getenv("BN_W13C_MIRROR") ? atoi(getenv("BN_W13C_MIRROR")) : 0;
        if ((iters <= 0 && !mirror) || bvh.numNodes < 7) return 0.;
        const auto t0 = std::chrono::steady_clock::now();
        float frac = 0.01f, stop = 0.001f; double budget = 30.;
        if (const char *e = getenv("BN_W13C_RIFRAC")) frac = (float)atof(e);
        if (const char *e = getenv("BN_W13C_RIBUDGET")) budget = atof(e);
        if (const char *e = getenv("BN_W13C_RISTOP")) stop = (float)atof(e);
        const bool all = getenv("BN_W13C_RIALL") && atoi(getenv("BN_W13C_RIALL"));
        const bool filt = getenv("BN_W13C_RIFILT") ? atoi(getenv("BN_W13C_RIFILT")) != 0 : true;
        unsigned nthreads = std::max(1u,std::min(64u,std::thread::hardware_concurrency()));
        if (const char *e = getenv("BN_W13C_RITHREADS")) nthreads = std::max(1,atoi(e));
        uint32_t parT = 0;
        if (const char *e = getenv("BN_W13C_RIPAR")) parT = (uint32_t)atoi(e);
        W13cRI R;
        const uint32_t nn = (uint32_t)bvh.numNodes;
        R.nd.resize(nn); R.par.assign(nn,0xffffffffu);
        cudaStreamSynchronize(s);
        cudaMemcpy(R.nd.data(),bvh.nodes,nn*sizeof(W13cRI::BNode),cudaMemcpyDefault);
        for (uint32_t i = 0; i < nn; i++) if (i != 1) R.setPar(i);
        const double sah0 = R.innerSum();
        if (const char *e = getenv("BN_W13C_RILCA")) R.logLCA = atoi(e);
        if (const char *e = getenv("BN_W13C_RILCAP")) R.logLCAprint = atoi(e);
        if (const char *e = getenv("BN_W13C_RILOG"))
          R.logBig = (float)atof(e)*W13cRI::ha(R.nd[0].bounds);
        double sahPrev = sah0;
        std::vector<std::pair<float,uint32_t>> cand;
        int it = 0; size_t moved = 0;
        for (; it < iters; it++) {
          if (iters <= 0) break;
          cand.clear();
          for (uint32_t i = 2; i < nn; i++) {
            if (R.par[i] == 0xffffffffu) continue;
            const float A = W13cRI::ha(R.nd[i].bounds);
            if (!R.inner(i)) { if (all) cand.push_back({A,i}); continue; }
            const float a0 = W13cRI::ha(R.nd[R.c0(i)].bounds),
              a1 = W13cRI::ha(R.nd[R.c0(i)+1].bounds);
            const float m = all ? A : A * (A/std::max(std::min(a0,a1),1e-30f))
              * (2.f*A/std::max(a0+a1,1e-30f));
            cand.push_back({m,i});
          }
          size_t k = std::max<size_t>(1,(size_t)(frac*nn));
          k = std::min(k,cand.size());
          std::nth_element(cand.begin(),cand.begin()+k,cand.end(),
                           [](const std::pair<float,uint32_t> &a,
                              const std::pair<float,uint32_t> &b)
                           { return a.first > b.first; });
          std::sort(cand.begin(),cand.begin()+k,
                    [](const std::pair<float,uint32_t> &a,
                       const std::pair<float,uint32_t> &b)
                    { return a.first > b.first; });
          if (parT > 0) { moved += parPass(R,parT,frac,all); k = 0; }
          if (filt && k > 0) {
            // parallel read-only search, then the sequential moves of the
            // candidates that would move (in the same order)
            std::vector<uint8_t> pr(k,0);
            std::atomic<size_t> nx(0);
            auto work = [&]() {
              std::vector<W13cRI::QE> qb;
              while (true) {
                const size_t j0 = nx.fetch_add(256);
                if (j0 >= k) break;
                for (size_t j = j0; j < std::min(k,j0+256); j++) {
                  const uint32_t n = cand[j].second;
                  pr[j] = R.par[n] != 0xffffffffu && (all || R.inner(n)) && R.promising(n,qb);
                }
              }
            };
            std::vector<std::thread> th;
            for (unsigned t = 0; t < nthreads; t++) th.emplace_back(work);
            for (auto &t : th) t.join();
            size_t w = 0;
            for (size_t j = 0; j < k; j++) if (pr[j]) cand[w++] = cand[j];
            if (getenv("BN_W13C_RIVERB"))
              printf("#w13c: filter: %zu of %zu candidates would move\n",w,k);
            k = w;
          }
          // a node's slot can change when it is moved; candidates are
          // slots, re-checked to be inner nodes at their turn
          std::vector<W13cRI::QE> qbuf;
          for (size_t j = 0; j < k; j++) {
            const uint32_t n = cand[j].second;
            if (R.par[n] == 0xffffffffu || (!all && !R.inner(n))) continue;
            moved += R.reinsert(n,0,qbuf);
          }
          const double sah = R.innerSum();
          const double el = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
          if (getenv("BN_W13C_RIVERB"))
            printf("#w13c: reinsert iter %d: inner-area sum %.6g (%.4f of start), %zu moved, %zu with LCA depth < %d, %.2f s\n",
                   it,sah,sah/sah0,moved,R.lcaMoves,R.logLCA,el);
          if (sah > sahPrev*(1.0-stop) || el > budget) { it++; break; }
          sahPrev = sah;
        }
        if (mirror) {
          // test: swap the two children of every inner node (same tree)
          size_t sw = 0;
          for (uint32_t i = 0; i < nn; i++) {
            if (i == 1 || !R.inner(i) || R.par[i] == 0xffffffffu && i != 0) continue;
            if (mirror == 2 && (i*2654435761u) & 0x10000u) continue;
            const uint32_t c = R.c0(i);
            std::swap(R.nd[c],R.nd[c+1]);
            R.setPar(c); R.setPar(c+1);
            sw++;
          }
          printf("#w13c: mirror %d: %zu pairs swapped\n",mirror,sw);
        }
        cudaMemcpy(bvh.nodes,R.nd.data(),nn*sizeof(W13cRI::BNode),cudaMemcpyDefault);
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        printf("#w13c: reinsertion: %u nodes, %d iters, %zu moves, inner-area sum %.4f of the SAH build, %.2f s\n",
               nn,it,moved,R.innerSum()/sah0,el);
        return el;
      }

  }
}
