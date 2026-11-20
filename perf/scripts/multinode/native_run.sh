#!/bin/bash
# native (no container) data-parallel run: native_run.sh JOBID NODES NP "BARNEY_CONFIG" TU TV [out.ppm]
# host Open MPI (not CUDA-aware) + UCX for host messages only; all GPU data over NCCL (all2all:lsa)
J=$1; NODES=$2; NP=$3; CFG=$4; TU=$5; TV=$6; OUTF=${7:-}
. "$(dirname "$0")/../env.sh"
export OMPI_MCA_pml=ucx OMPI_MCA_btl=^openib,smcuda TCRT_SCENE=blobs TCRT_SPLIT=${TCRT_SPLIT:-} BARNEY_CONFIG="$CFG"
export BN_LIBPATH=$R/deps/nccl-2.32/lib:$R/install-gb/opt_mpi_sys/lib:$R/install/lib
srun --jobid=$J --overlap --gres=gpu:4 -N$NODES -n$NP --ntasks-per-node=$((NP/NODES)) --mpi=pmix \
  bash $PERF/scripts/multinode/rank_wrap.sh $BENCH_MPI_SYS barney_cuda 1920 1080 20 1 4 4 $TU $TV $OUTF
