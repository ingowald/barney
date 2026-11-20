# Common paths, sourced by every script in perf/scripts.
# Workspace layout (ROOT, default: the directory that contains this barney checkout):
#   $ROOT/barney/          this repository (scripts live in barney/perf)
#   $ROOT/ANARI-SDK/       ANARI-SDK checkout (v0.16.0-87-ga0a3402)
#   $ROOT/install/         ANARI-SDK install
#   $ROOT/install-gb/<v>/  barney installs: opt (this branch), li_p1 (pre-optimization
#                          reference, branch perf-p1), var_<name> (experiment variants)
#   $ROOT/build/<v>/       cmake build trees
#   $ROOT/bench/           barney_bench binaries (perf/bench/Makefile)
#   $OUT                   images, logs, profiles (default $ROOT/perf-out)
PERF=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${ROOT:-$(cd "$PERF/../.." && pwd)}
BARNEY=${BARNEY:-$ROOT/barney}
BENCH=${BENCH:-$ROOT/bench/barney_bench}
BENCH_MPI=${BENCH_MPI:-$ROOT/bench/barney_bench_mpi}
BENCH_MPI_SYS=${BENCH_MPI_SYS:-$ROOT/bench/barney_bench_mpi_sys}
OUT=${OUT:-$ROOT/perf-out}
mkdir -p "$OUT"
R=$ROOT
