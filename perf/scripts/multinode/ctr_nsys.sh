#!/bin/bash
# in the NVHPC container: nsys per rank of the weak-scaling runs (ours, ring and all-to-all)
. "$(dirname "$0")/../env.sh"; M=$PERF/scripts/multinode; OUT=$OUT/nsys; mkdir -p $OUT
H=/opt/nvidia/hpc_sdk/Linux_aarch64/25.7/comm_libs/12.9/hpcx/latest
NSYS=$(ls -d /hostnsys/2026.3.2/target-linux-*/nsys | head -1)
export TCRT_SCENE=blobs TMPDIR=/tmp
for NP in 1 2 4; do
  case $NP in 1) T="1400 700";; 2) T="1980 990";; 4) T="2800 1400";; esac
  for mode in ring a2a; do
    cfg=triSAH=on; [ $mode = a2a ] && cfg=triSAH=on:all2all=on
    export BARNEY_CONFIG=$cfg BN_LIBPATH=$H/ompi/lib:$H/ucx/lib:$ROOT/install-gb/opt_mpi/lib:$ROOT/install/lib
    bash $M/ctr_run.sh $NP $NSYS profile -t cuda,nvtx,mpi,osrt --mpi-impl=openmpi --cuda-memory-usage=false \
      -f true -o $OUT/${mode}_np${NP}_r%q{OMPI_COMM_WORLD_RANK} $BENCH_MPI barney_cuda 1920 1080 10 1 4 4 $T 2>&1 | grep RESULT
  done
done
