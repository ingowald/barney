#!/bin/bash
# nsys (1 GPU + 4 GPU) and ncu (1 GPU, one frame) of the current opt/trace-sol build: capture.sh JOBID
J=$1; . "$(dirname "$0")/env.sh"; OUT=$OUT/profiles; mkdir -p $OUT; cd $OUT
run() { srun --jobid=$J --overlap -N1 -n1 --gres=gpu:4 "$@"; }
echo "== build"; run bash -c "cmake --build $R/build/opt -j 72 >$OUT/build.log 2>&1 && cmake --install $R/build/opt >>$OUT/build.log && cmake --build $R/build/opt_mpi_sys -j 72 >>$OUT/build.log 2>&1 && cmake --install $R/build/opt_mpi_sys >>$OUT/build.log && echo BUILD_OK"
B="env CUDA_VISIBLE_DEVICES=0 TCRT_SCENE=blobs BARNEY_CONFIG=triSAH=on LD_LIBRARY_PATH=$R/install-gb/opt/lib:$R/install/lib"
echo "== 1 GPU timing 125M"; run $B $BENCH barney_cuda 1920 1080 20 1 4 4 2800 1400 $OUT/blobs125M_1gpu.ppm 2>&1 | grep RESULT
echo "== nsys 1 GPU"; run $B /usr/local/cuda/bin/nsys profile -t cuda,nvtx,osrt --stats=false -o $OUT/nsys_1gpu_125M -f true \
  $BENCH barney_cuda 1920 1080 20 1 4 4 2800 1400 2>&1 | grep -E "RESULT|Generated|rror"
echo "== nsys 4 GPU (native, all2all lsa)"
export OMPI_MCA_pml=ucx OMPI_MCA_btl=^openib,smcuda TCRT_SCENE=blobs BARNEY_CONFIG="triSAH=on:all2all=on:lsa=on"
export BN_LIBPATH=$R/deps/nccl-2.32/lib:$R/install-gb/opt_mpi_sys/lib:$R/install/lib
srun --jobid=$J --overlap --gres=gpu:4 -N1 -n4 --ntasks-per-node=4 --mpi=pmix bash $PERF/scripts/multinode/rank_wrap.sh \
  /usr/local/cuda/bin/nsys profile -t cuda,nvtx,osrt,mpi --mpi-impl=openmpi --stats=false -o $OUT/nsys_4gpu_125M_rank%q{SLURM_PROCID} -f true \
  $BENCH_MPI_SYS barney_cuda 1920 1080 20 1 4 4 2800 1400 2>&1 | grep -E "RESULT|Generated|rror"
unset BARNEY_CONFIG
echo "== ncu 1 GPU frame 125M"; run bash -c "mkdir -p ${TMPDIR:-/tmp/$USER-ncu}; export TMPDIR=${TMPDIR:-/tmp/$USER-ncu}; $B /usr/local/cuda/bin/ncu --set full --import-source yes -k regex:'Rays|linearize' --launch-skip 44 --launch-count 11 -o $OUT/ncu_frame_125M -f $BENCH barney_cuda 1920 1080 1 1 4 4 2800 1400" > $OUT/ncu_frame_125M.log 2>&1; tail -3 $OUT/ncu_frame_125M.log
echo "== ncu 1 GPU frame 4.2M"; run bash -c "mkdir -p ${TMPDIR:-/tmp/$USER-ncu}; export TMPDIR=${TMPDIR:-/tmp/$USER-ncu}; $B /usr/local/cuda/bin/ncu --set full --import-source yes -k regex:'Rays|linearize' --launch-skip 44 --launch-count 11 -o $OUT/ncu_frame_4M -f $BENCH barney_cuda 1920 1080 1 1 4 4 512 256" > $OUT/ncu_frame_4M.log 2>&1; tail -3 $OUT/ncu_frame_4M.log
echo DONE
