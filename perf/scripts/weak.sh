#!/bin/bash
# frame time vs triangles (4x4 blobs, tessellation grows): weak.sh LABEL INSTALL LIBNAME CFG
. "$(dirname "$0")/env.sh"; OUT=$OUT/weak; mkdir -p $OUT
LABEL=$1; INST=$2; LIBN=$3; CFG=$4
export CUDA_VISIBLE_DEVICES=${GPU:-0} TCRT_SCENE=blobs
for tess in "256 128" "512 256" "1024 512" "2048 1024" "2800 1400" "4096 2048"; do
  set -- $tess
  R=$(BARNEY_CONFIG=$CFG LD_LIBRARY_PATH=$ROOT/install-gb/$INST/lib:$ROOT/install/lib timeout 1800 \
      $BENCH $LIBN 1920 1080 20 1 4 4 $1 $2 $OUT/${LABEL}_${1}x$2.ppm 2>&1)
  echo "$LABEL tess=${1}x$2 $(echo "$R" | grep -o 'tris=[0-9]*') $(echo "$R" | grep RESULT | sed 's/.*: //; s/ ms.*//')"
done
