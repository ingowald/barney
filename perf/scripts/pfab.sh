#!/bin/bash
# prefetch / quant A/B over scene size: pfab.sh  (one GPU)
. "$(dirname "$0")/env.sh"; export CUDA_VISIBLE_DEVICES=${GPU:-0} TCRT_SCENE=blobs
for tess in "512 256 30" "2048 1024 20" "2800 1400 20"; do set -- $tess
  for v in ${VARIANTS:-"opt:triSAH=on" "var_pfl2x1:triSAH=on" "var_pfl2x4:triSAH=on" "var_pfl1x1:triSAH=on" "opt:triSAH=on:wideSAH=off" "var_quant:triSAH=on"}; do
    lib=${v%%:*}; cfg=${v#*:}
    T=$(BARNEY_CONFIG=$cfg LD_LIBRARY_PATH=$ROOT/install-gb/$lib/lib:$ROOT/install/lib $BENCH barney_cuda 1920 1080 $3 1 4 4 $1 $2 $OUT/pf.ppm 2>&1 | grep RESULT | sed 's/.*: //; s/ ms.*//')
    printf "%-10s %-12s %-26s %8s ms\n" ${1}x$2 $lib $cfg $T
  done
done
