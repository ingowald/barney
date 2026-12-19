#!/bin/bash
# UCX 1.20.0 with CUDA support -> $ROOT/deps/ucx120-cuda (run on a GB200 node).
# The cluster's Open MPI and UCX are not CUDA-aware, and barney passes device
# pointers to MPI: small device-memory sends segfault (e.g., the MPI context's
# device-memory self-test with 2+ ranks). Same UCX version as the system's, so
# the system Open MPI loads it; multinode/rank_wrap.sh puts it first on the
# library path of every rank.
set -eo pipefail
. "$(dirname "$0")/env.sh"
D=$ROOT/deps; mkdir -p $D/ucx120src
cd $D/ucx120src
[ -d ucx-1.20.0 ] || { curl -sSfL -o ucx-1.20.0.tar.gz \
  https://github.com/openucx/ucx/releases/download/v1.20.0/ucx-1.20.0.tar.gz
  tar xzf ucx-1.20.0.tar.gz; }
cd ucx-1.20.0
./contrib/configure-release --prefix=$D/ucx120-cuda --enable-mt --without-java \
  --without-go --with-cuda=/usr/local/cuda --with-verbs --with-rdmacm > $D/ucx120_cfg.log 2>&1
make -j ${J:-72} > $D/ucx120_build.log 2>&1
make install > $D/ucx120_install.log 2>&1
$D/ucx120-cuda/bin/ucx_info -d | grep -q "Transport: cuda_copy"
echo UCX_CUDA_OK
