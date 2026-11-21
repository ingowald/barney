#!/bin/bash
# volume A/B in one install: nasa_vol_ab.sh INST "ENV=VAL..." ["ENV=VAL..." ...]
# (first config = reference image); scenes nasavol and nasavol+tri
. "$(dirname "$0")/env.sh"; OUT=$OUT/vol_ab; mkdir -p $OUT
INST=$1; shift
[ -f $ROOT/install-gb/$INST/lib/libanari_library_barney_cuda.so ] || { echo "no install-gb/$INST: build it first"; exit 1; }
export CUDA_VISIBLE_DEVICES=${GPU:-0} LD_LIBRARY_PATH=$ROOT/install-gb/$INST/lib:$ROOT/install/lib
for sc in ${SCENES:-nasavol nasavol+tri}; do
  scene=${sc%+tri}; tri=; [ $sc != $scene ] && tri=$TCRT_NASA_TRI
  ref=
  for cfg in "$@"; do
    tag=$(echo "$cfg" | tr ' =' '_-'); img=$OUT/${sc}_${INST}_$tag.ppm
    r=$(env $cfg TCRT_SCENE=$scene TCRT_NASA_TRI=$tri timeout 1800 $BENCH barney_cuda 1920 1080 ${FRAMES:-20} 1 4 4 0 0 $img 2>&1)
    ms=$(echo "$r" | grep RESULT | sed 's/.*: //; s/ ms.*//'); fst=$(echo "$r" | grep -o "first frame[^:]*: [0-9.]*" | sed 's/.*: //')
    d=""; [ -n "$ref" ] && d=$(python3 $PERF/scripts/imgdiff.py $img $ref | tail -1); [ -z "$ref" ] && ref=$img
    echo "$sc [$cfg] ${ms:-FAIL} ms (first frame ${fst} ms)  $d"
    [ -z "$ms" ] && echo "$r" | tail -3
  done
done
