#!/bin/bash
# NASA scenes across builds: this branch (opt), fork before the trace optimizations
# (li_p1), upstream barney CUDA and OptiX (li_orig, build with scripts in README):
# nasa_ab.sh [frames]   (needs TCRT_NASA_VTP / _TRI / _AMR, see data/prepare_nasa.sh)
. "$(dirname "$0")/env.sh"; OUT=$OUT/nasa_ab; mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=${GPU:-0}
F=${1:-20}
for sc in ${SCENES:-nasa nasavol nasavol+tri}; do
  scene=${sc%+tri}; tri=$TCRT_NASA_TRI; [ $sc = nasavol ] && tri=
  for b in "ours:opt:barney_cuda:triSAH=on" "split-preopt:li_p1:barney_cuda:triSAH=on" \
           "upstream-optix:li_orig:barney_optix:" "upstream-cuda:li_orig:barney_cuda:"; do
    IFS=: read name inst lib cfg <<< "$b"
    img=$OUT/${sc}_$name.ppm
    r=$(TCRT_SCENE=$scene TCRT_NASA_TRI=$tri BARNEY_CONFIG=$cfg LD_LIBRARY_PATH=$ROOT/install-gb/$inst/lib:$ROOT/install/lib \
        timeout 1800 $BENCH $lib 1920 1080 $F 1 4 4 0 0 $img 2>&1)
    ms=$(echo "$r" | grep RESULT | sed 's/.*: //; s/ ms.*//')
    d=""; [ $name != ours ] && [ -n "$ms" ] && d=$(python3 $PERF/scripts/imgdiff.py $img $OUT/${sc}_ours.ppm | tail -1)
    echo "$sc $name ${ms:-FAIL} ms  $d"
    [ -z "$ms" ] && echo "$r" | grep -iE "error|fault|abort" | head -2
  done
done
