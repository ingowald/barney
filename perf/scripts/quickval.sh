#!/bin/bash
# quick: scenes x configs for opt vs var_base (same session)
. "$(dirname "$0")/env.sh"; export CUDA_VISIBLE_DEVICES=0
for S in alpha blobs instances blobs+cut; do for c in "opt:triSAH=on" "nosoup:triSAH=on:triSoup=off"; do tag=${c%%:*}; cfg=${c#*:}
  for v in var_base opt; do export TCRT_SCENE=$S
    T=$(LD_LIBRARY_PATH=$R/install-gb/$v/lib:$R/install/lib BARNEY_CONFIG=$cfg $BENCH barney_cuda 1920 1080 30 1 4 4 512 256 2>&1 | grep RESULT | sed 's/.*: //; s/ ms.*//')
    echo "$S $tag $v $T"; done; done; done
