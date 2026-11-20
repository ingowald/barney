#!/bin/bash
# inside the NVHPC container: launch NP ranks with HPC-X mpirun on this node
# (HPC-X's PMIx does not match Slurm's pmix_v4, so srun --mpi=pmix fails)
H=/opt/nvidia/hpc_sdk/Linux_aarch64/25.7/comm_libs/12.9/hpcx/latest
export OPAL_PREFIX=$H/ompi PATH=$H/ompi/bin:$PATH
for v in $(env | grep -oE '^(SLURM|PMIX|PMI)_[A-Za-z0-9_]*'); do unset "$v"; done
NP=$1; shift
exec mpirun -np $NP --allow-run-as-root --bind-to none \
  --mca plm ^slurm --mca ras ^slurm --mca pml ob1 --mca btl self,smcuda,tcp \
  -x TCRT_SCENE -x TCRT_SPLIT -x BARNEY_CONFIG -x BN_LIBPATH \
  bash -c 'export CUDA_VISIBLE_DEVICES=$OMPI_COMM_WORLD_LOCAL_RANK LD_LIBRARY_PATH=$BN_LIBPATH:$LD_LIBRARY_PATH; exec "$@"' _ "$@"
