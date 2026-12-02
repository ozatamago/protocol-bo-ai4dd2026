#!/usr/bin/env bash
# Section 4.2 (optimization and transfer across protocols): all runs of the paper, then the aggregate.
# Same settings as workflows/m10e_run_all.sh (which also ran a determinism check and a calibration gate).
# The paper's runs (results/u15_comparison/m10e_*) used 8 V100 with one GPU per worker; ProtocolUCB takes about
# 20 min per replicate on one V100. Run names get the prefix $PREFIX (default "rerun_").
# usage: WORKERS=8 bash scripts/run_section42.sh        (set PY to choose the Python interpreter)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}; WORKERS=${WORKERS:-1}; REPS=${REPS:-128}; PREFIX=${PREFIX:-rerun_}
H=../results/u15_comparison
COMMON="--families PB-W16 PB-WIND16 --replicates $REPS --workers $WORKERS --gpus-per-worker 1 --total-observations 40 --particles 16384 --pcn-mode segment-blocked --pcn-steps 48"
cd "$ROOT/experiments"
$PY u15_compare.py $COMMON --arms indep_single random --run-name ${PREFIX}m10e_cpu_arms \
    --fixed-hypers-json PB-W16=$H/single_fixed_hypers_PB-W16.json PB-WIND16=$H/single_fixed_hypers_PB-WIND16.json
$PY u15_compare.py $COMMON --arms indep_gpn --run-name ${PREFIX}m10e_indep_gpn
$PY u15_compare.py $COMMON --arms shared_gpn --run-name ${PREFIX}m10e_shared_gpn
C=$H/${PREFIX}m10e_combined
for F in PB-W16 PB-WIND16; do
  mkdir -p $C/$F
  for A in indep_single random; do ln -sfn ../../${PREFIX}m10e_cpu_arms/$F/$A $C/$F/$A; done
  ln -sfn ../../${PREFIX}m10e_indep_gpn/$F/indep_gpn $C/$F/indep_gpn
  ln -sfn ../../${PREFIX}m10e_shared_gpn/$F/shared_gpn $C/$F/shared_gpn
done
$PY u15_compare_aggregate.py --run-dir $C --output-dir $C/aggregate
