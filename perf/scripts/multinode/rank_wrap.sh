#!/bin/bash
# one GPU per rank; library path set here because the node environment
# replaces LD_LIBRARY_PATH passed through srun --export. The CUDA-enabled
# UCX (build_ucx_cuda.sh; UCX_CUDA_LIB overrides its location) goes first,
# so MPI can send and receive device memory.
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
UCX_CUDA_LIB=${UCX_CUDA_LIB:-$(cd "$(dirname "$0")/../../../.." && pwd)/deps/ucx120-cuda/lib}
[ -d "$UCX_CUDA_LIB" ] && BN_LIBPATH=$UCX_CUDA_LIB:$BN_LIBPATH
export LD_LIBRARY_PATH=$BN_LIBPATH:$LD_LIBRARY_PATH
exec "$@"
