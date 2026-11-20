#!/bin/bash
# in the NVHPC container: weak scaling, ~31M triangles per GPU (data-parallel slices),
# ring (default) vs all-to-all, ours (opt_mpi) vs upstream OptiX (mpi_orig)
. "$(dirname "$0")/../env.sh"; M=$PERF/scripts/multinode
H=/opt/nvidia/hpc_sdk/Linux_aarch64/25.7/comm_libs/12.9/hpcx/latest
export TCRT_SCENE=blobs
for NP in 1 2 4; do
  case $NP in 1) T="1400 700";; 2) T="1980 990";; 4) T="2800 1400";; esac
  for s in "ours_ring:opt_mpi:barney_cuda:triSAH=on" "ours_a2a:opt_mpi:barney_cuda:triSAH=on:all2all=on" "ours_nccl:opt_mpi:barney_cuda:triSAH=on:all2all=on:nccl=on" "ours_direct:opt_mpi:barney_cuda:triSAH=on:all2all=on:direct=on" "ours_lsa:opt_mpi:barney_cuda:triSAH=on:all2all=on:lsa=on" \
           "optix_ring:mpi_orig:barney_optix:" "optix_a2a:mpi_orig:barney_optix:all2all=on"; do
    [ -n "$SERIES" ] && [[ " $SERIES " != *" ${s%%:*} "* ]] && continue
    IFS=: read name inst lib cfg <<< "${s%%:*}:$(echo $s | cut -d: -f2-3):$(echo $s | cut -d: -f4-)"
    export BARNEY_CONFIG=$cfg BN_LIBPATH=$H/ompi/lib:$H/ucx/lib:$ROOT/deps/nccl-2.32/lib:$ROOT/install-gb/$inst/lib:$ROOT/install/lib
    r=$(timeout 1200 bash $M/ctr_run.sh $NP $BENCH_MPI $lib 1920 1080 20 1 4 4 $T $OUT/weak_${name}_np$NP.ppm 2>&1)
    echo "np=$NP $name $(echo "$r" | grep -o 'tris=[0-9]*') $(echo "$r" | grep RESULT | sed 's/.*: //; s/ ms.*//')"
    echo "$r" | grep -q RESULT || echo "$r" | tail -4
  done
done
