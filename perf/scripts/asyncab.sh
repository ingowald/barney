#!/bin/bash
# A/B of the async m3 kernel: asyncab.sh "K..." "tess..." [frames]
. "$(dirname "$0")/env.sh"; OUT=$OUT/async; mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=${GPU:-0} TCRT_SCENE=${SCENE:-blobs} BARNEY_CONFIG=${CFG:-triSAH=on} LD_LIBRARY_PATH=$R/install-gb/${INST:-opt}/lib:$R/install/lib
for t in $2; do tu=${t%x*}; tv=${t#*x}
  for k in $1; do
    T=$(BARNEY_TRI_ASYNC=$k timeout 900 $BENCH barney_cuda 1920 1080 ${3:-20} 1 4 4 $tu $tv $OUT/${TCRT_SCENE}_${t}_k$k.ppm 2>&1 | grep -E "RESULT|rror|fault" | sed 's/.*: //; s/ ms.*//')
    d=""; [ $k != 0 ] && d=$(python3 $PERF/scripts/imgdiff.py $OUT/${TCRT_SCENE}_${t}_k$k.ppm $OUT/${TCRT_SCENE}_${t}_k0.ppm 2>&1 | tail -1)
    echo "$TCRT_SCENE $t K=$k ${T} ms  $d"
  done
done
