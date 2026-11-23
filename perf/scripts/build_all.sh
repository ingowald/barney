#!/bin/bash
# Build everything the experiments need (run on a GB200 node; ~15 min):
#   ANARI-SDK -> $ROOT/install, barney (this checkout) -> install-gb/opt,
#   pre-optimization reference (commit 9cad611, branch perf-p1) -> install-gb/li_p1,
#   barney_bench -> $ROOT/bench.  MPI=1 also builds the system-MPI + NCCL variant
#   (install-gb/opt_mpi_sys, bench/barney_bench_mpi_sys) used by the multi-GPU runs.
set -eo pipefail
. "$(dirname "$0")/env.sh"
J=${J:-72}
mkdir -p $ROOT/build $ROOT/install-gb
# 1. ANARI-SDK (pinned)
if [ ! -d $ROOT/ANARI-SDK ]; then
  git clone https://github.com/KhronosGroup/ANARI-SDK.git $ROOT/ANARI-SDK
  git -C $ROOT/ANARI-SDK checkout a0a3402
fi
if [ ! -f $ROOT/install/lib/libanari.so ]; then
  cmake -S $ROOT/ANARI-SDK -B $ROOT/build/anari -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$ROOT/install -DBUILD_TESTING=OFF -DBUILD_VIEWER=OFF \
    -DBUILD_EXAMPLES=ON -DBUILD_HELIDE_DEVICE=OFF
  cmake --build $ROOT/build/anari -j $J && cmake --install $ROOT/build/anari
fi
barney() { # name srcdir [extra cmake args...]
  local n=$1 src=$2; shift 2
  cmake -S $src -B $ROOT/build/$n -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=$ROOT/install-gb/$n -DCMAKE_PREFIX_PATH=$ROOT/install \
    -DBARNEY_BACKEND_OPTIX=OFF -DBARNEY_BACKEND_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=100 \
    -DCMAKE_CUDA_FLAGS=-lineinfo "$@" > $ROOT/build/$n.cfg.log 2>&1
  cmake --build $ROOT/build/$n -j $J > $ROOT/build/$n.build.log 2>&1
  cmake --install $ROOT/build/$n > /dev/null
  echo "BUILT $n"
}
git -C $BARNEY submodule update --init --recursive
# bd_optims: cuBQL edit used by barney's generic two-level kernels (w9d L1
# prefetch, extra w9dPf argument); applied once, idempotent
if ! grep -q w9dPf $BARNEY/submodules/cuBQL/cuBQL/traversal/rayQueries.h; then
  (cd $BARNEY && patch -p1 < perf/patches/cubql_w9d_pf.patch)
fi
# 2. this branch
barney opt $BARNEY -DBARNEY_MPI=OFF
# 3. reference: the fork before the trace optimizations (validate.sh compares against it)
if [ ! -d $ROOT/barney-p1 ]; then
  git -C $BARNEY worktree add $ROOT/barney-p1 9cad611
  git -C $ROOT/barney-p1 submodule update --init --recursive
fi
barney li_p1 $ROOT/barney-p1 -DBARNEY_MPI=OFF
# 4. benchmark app
make -C $PERF/bench ROOT=$ROOT
# 5. optional: system Open MPI + NCCL (>= 2.28 for symmetric windows; 2.32.6 was used) in
#    $ROOT/deps/nccl-2.32
if [ "${MPI:-0}" = 1 ]; then
  barney opt_mpi_sys $BARNEY -DBARNEY_MPI=ON -DBARNEY_NCCL=ON -DNCCL_ROOT=$ROOT/deps/nccl-2.32
  make -C $PERF/bench ROOT=$ROOT mpi_sys
fi
echo BUILD_ALL_OK
