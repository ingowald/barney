#!/bin/bash
# full ncu of one frame (all kernels), table of SOL metrics: frameprof.sh TAG
. "$(dirname "$0")/env.sh"; OUT=$OUT/$1; mkdir -p $OUT
mkdir -p ${TMPDIR:-/tmp/$USER-ncu}; export TMPDIR=${TMPDIR:-/tmp/$USER-ncu} CUDA_VISIBLE_DEVICES=0 TCRT_SCENE=${SCENE:-blobs} BARNEY_CONFIG=${CFG:-triSAH=on}
LD_LIBRARY_PATH=$ROOT/install-gb/opt/lib:$ROOT/install/lib ncu --set full --import-source yes -k regex:"Rays|linearize" --launch-skip 44 --launch-count 11 -o $OUT/frame -f $BENCH barney_cuda 1920 1080 1 1 ${GRID:-4 4 512 256} > $OUT/frame.log 2>&1
ncu --import $OUT/frame.ncu-repz --csv --page raw > $OUT/frame.raw.csv 2>/dev/null
python3 - $OUT/frame.raw.csv <<'PY'
import csv,sys
rows=list(csv.reader(open(sys.argv[1]))); h=rows[0]; u=rows[1]
def g(r,k):
    try:
        v=float(r[h.index(k)].replace(',','') or 0)
        return v
    except: return float('nan')
def us(r):
    v=g(r,'gpu__time_duration.sum'); unit=u[h.index('gpu__time_duration.sum')]
    return v/1000 if unit=='ns' else v*1000 if unit=='ms' else v
print(f"{'kernel':20}{'us':>7}{'regs':>5}{'occ':>5}{'SM%':>5}{'L1%':>5}{'L2%':>5}{'DRAM%':>6}{'issue':>6}{'simt':>6}  top stall")
for r in rows[2:]:
    n=r[h.index('Kernel Name')].split('(')[0].split('::')[-1].replace('rtc_cuda_run_traceRays_','')
    st=[(k.replace('smsp__pcsamp_warps_issue_stalled_',''),float(r[j] or 0)) for j,k in enumerate(h) if k.startswith('smsp__pcsamp_warps_issue_stalled_') and not k.endswith('not_issued')]
    st.sort(key=lambda x:-x[1]); t=sum(x[1] for x in st) or 1
    print(f"{n[:20]:20}{us(r):7.0f}{g(r,'launch__registers_per_thread'):5.0f}{g(r,'sm__warps_active.avg.pct_of_peak_sustained_active'):5.0f}{g(r,'sm__throughput.avg.pct_of_peak_sustained_elapsed'):5.0f}{g(r,'l1tex__throughput.avg.pct_of_peak_sustained_active'):5.0f}{g(r,'lts__throughput.avg.pct_of_peak_sustained_elapsed'):5.0f}{g(r,'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'):6.1f}{g(r,'smsp__issue_active.avg.pct_of_peak_sustained_active'):6.0f}{g(r,'smsp__thread_inst_executed_per_inst_executed.ratio'):6.1f}  "+", ".join(f"{k} {100*v/t:.0f}%" for k,v in st[:2]))
PY
