#!/bin/bash
# variant of the opt build: build_var.sh NAME "CUDA defines"
. "$(dirname "$0")/env.sh"; N=$1; F=$2
cmake -S $R/barney -B $R/build/var_$N -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$R/install-gb/var_$N \
  -DCMAKE_PREFIX_PATH=$R/install -DBARNEY_BACKEND_OPTIX=OFF -DBARNEY_BACKEND_CUDA=ON -DBARNEY_MPI=OFF $CMX \
  -DCMAKE_CUDA_ARCHITECTURES=${ARCH:-100} -DCMAKE_CUDA_FLAGS="-lineinfo $F" > $R/build/var_$N.cfg.log 2>&1 || { echo "CFG FAIL $N"; exit 1; }
cmake --build $R/build/var_$N -j ${J:-18} > $R/build/var_$N.build.log 2>&1 || { echo "BUILD FAIL $N"; grep -m5 error $R/build/var_$N.build.log; exit 1; }
cmake --install $R/build/var_$N > /dev/null && echo "BUILT $N $(cuobjdump --dump-resource-usage $R/build/var_$N/libanari_library_barney_cuda.so 2>/dev/null | grep -A1 -E 'traceRays_m3[^a0-9]' | grep -o 'REG:[0-9]* STACK:[0-9]* SHARED:[0-9]*')"
