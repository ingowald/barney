#!/bin/bash
# scaling study: scale.sh OUTDIR "W H gx gy tu tv frames" ...
. "$(dirname "$0")/env.sh"; OUT=$1; shift; mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=${GPU:-0} TCRT_SCENE=blobs
for spec in "$@"; do
  set -- $spec; W=$1 H=$2 GX=$3 GY=$4 TU=$5 TV=$6 F=$7; tag=${W}x${H}_${GX}x${GY}_${TU}x${TV}
  for v in "r9:base_r10:triSAH=on" "r11:opt:triSAH=on:wideSAH=off" "r12:opt:triSAH=on"; do
    name=${v%%:*}; rest=${v#*:}; lib=${rest%%:*}; cfg=${rest#*:}
    t0=$(date +%s)
    R=$(BARNEY_CONFIG=$cfg LD_LIBRARY_PATH=$ROOT/install-gb/$lib/lib:$ROOT/install/lib \
        $BENCH barney_cuda $W $H $F 1 $GX $GY $TU $TV $OUT/${tag}_$name.ppm 2>&1)
    ms=$(echo "$R" | grep RESULT | sed 's/.*: //; s/ ms.*//'); tris=$(echo "$R" | grep -o "tris=[0-9]*")
    d=""; [ $name != r9 ] && d=$(python3 $PERF/scripts/imgdiff.py $OUT/${tag}_$name.ppm $OUT/${tag}_r9.ppm | sed 's/.*mean signed/signed/')
    echo "$tag $tris $name ${ms:-FAIL} ms (run $(( $(date +%s)-t0 )) s) $d"
    [ -z "$ms" ] && echo "$R" | tail -3
  done
done
