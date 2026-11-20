#!/bin/bash
# one GPU per rank; library path set here because the node environment
# replaces LD_LIBRARY_PATH passed through srun --export
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
export LD_LIBRARY_PATH=$BN_LIBPATH:$LD_LIBRARY_PATH
exec "$@"
