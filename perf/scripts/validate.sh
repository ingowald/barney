#!/bin/bash
# Full validation: every scene x {optimized default, fallbacks} vs the legacy kernel
# (pre-optimization build li_p1, splitTrace=off) at 30 frames; noise-floor check.
. "$(dirname "$0")/env.sh"; OUT=$OUT/validate; mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=0
OPT=$ROOT/install-gb/opt/lib:$ROOT/install/lib; PRE=$ROOT/install-gb/li_p1/lib:$ROOT/install/lib
run() { LD_LIBRARY_PATH=$1 BARNEY_CONFIG=$2 $BENCH barney_cuda 1920 1080 30 1 4 4 512 256 $3 2>&1 | grep RESULT | sed 's/.*: //; s/ ms.*//'; }
for S in blobs instances alpha alphamix mixed spheres tubes zoo volume volmix blobs+cut mixed+cut volmix+cut; do
  export TCRT_SCENE=$S
  L=$(run $PRE splitTrace=off $OUT/${S}_legacy.ppm)
  P=$(run $PRE triSAH=on $OUT/${S}_pre.ppm)
  noise=$(python3 $PERF/scripts/imgdiff.py $OUT/${S}_pre.ppm $OUT/${S}_legacy.ppm | sed 's/.*worst 16x16-block mean //')
  for c in "opt:triSAH=on" "nosah:" "nowide:triSAH=on:triWide=off" "nosoup:triSAH=on:triSoup=off" "tc:triSAH=on:tcTrace=on" "noanyhit:triSAH=on:shadowAnyHit=off"; do
    tag=${c%%:*}; cfg=${c#*:}
    T=$(run $OPT "$cfg" $OUT/${S}_$tag.ppm)
    d=$(python3 $PERF/scripts/imgdiff.py $OUT/${S}_$tag.ppm $OUT/${S}_legacy.ppm | sed 's/.*mean signed //')
    echo "$S $tag ms=$T (pre $P, legacy $L) | vs legacy: signed $d | pre-vs-legacy block $noise"
  done
done
