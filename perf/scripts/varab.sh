#!/bin/bash
# A/B of install variants: varab.sh "inst..." "tess..." [frames]
. "$(dirname "$0")/env.sh"; OUT=$OUT/var; mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=${GPU:-0} TCRT_SCENE=${SCENE:-blobs} BARNEY_CONFIG=${CFG:-triSAH=on}
for t in $2; do tu=${t%x*}; tv=${t#*x}
  for v in $1; do
    [ -f $R/install-gb/$v/lib/libanari_library_barney_cuda.so ] || { echo "$t $v: no install"; continue; }
    T=$(LD_LIBRARY_PATH=$R/install-gb/$v/lib:$R/install/lib timeout 900 $BENCH barney_cuda 1920 1080 ${3:-20} 1 4 4 $tu $tv $OUT/${t}_$v.ppm 2>&1 | grep -E "RESULT|rror|fault" | sed 's/.*: //; s/ ms.*//')
    d=""; [ $v != opt ] && d=$(python3 $PERF/scripts/imgdiff.py $OUT/${t}_$v.ppm $OUT/${t}_opt.ppm 2>&1 | tail -1)
    echo "$t $v ${T} ms  $d"
  done
done
