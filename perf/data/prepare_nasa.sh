#!/bin/bash
# NASA LAVA Genesis-capsule case -> barney_bench inputs in $ROOT/data/nasa (~10 min, ~4 GB):
#   mach1.tri   sonic surface (Mach 1.0) from the AMR volume, 37.5M triangles
#   mach.tri    Mach 1.0 + 1.3 isosurfaces, 78M triangles (encloses the camera: not for images)
#   mach.amr    Mach field, all 10 levels (338K blocks, 173M cells)
# NASA_DIR: directory with Cart.000035000.hdf5 and surf000.Cart.000009000.vtp
. "$(dirname "$0")/../scripts/env.sh"
NASA_DIR=${NASA_DIR:-/lustre/aparis/research/nasa}
D=$ROOT/data/nasa; mkdir -p $D
[ -x $ROOT/venv/bin/python ] || { python3 -m venv $ROOT/venv && $ROOT/venv/bin/pip install --quiet h5py numpy pillow; }
PY=$ROOT/venv/bin/python
$PY $PERF/data/nasa_iso.py $NASA_DIR/Cart.000035000.hdf5 $D/mach1.tri Mach 1.0
$PY $PERF/data/nasa_amr.py $NASA_DIR/Cart.000035000.hdf5 $D/mach.amr Mach
[ "${FULL:-0}" = 1 ] && $PY $PERF/data/nasa_iso.py $NASA_DIR/Cart.000035000.hdf5 $D/mach.tri Mach 1.0 1.3
ln -sf $NASA_DIR/surf000.Cart.000009000.vtp $D/capsule.vtp
echo "export TCRT_NASA_VTP=$D/capsule.vtp TCRT_NASA_TRI=$D/mach1.tri TCRT_NASA_AMR=$D/mach.amr"
