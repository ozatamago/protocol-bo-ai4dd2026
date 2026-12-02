#!/usr/bin/env bash
# Section 4.1 (compositional modeling): all runs of the paper, then the aggregates.
# The paper's runs (results/u14_comparison/m{5,6}_*) used 8 V100; the GPN arms need the same number of GPUs per
# worker as in the paper to reproduce the records bit for bit (one GPU for 4,096 and 32,768 particles, two for
# 262,144). Run names get the prefix $PREFIX (default "rerun_") so that the published records stay unchanged.
# GPN_ARMS selects the GPN-UCB arms (default: all three); with one GPU, use GPN_ARMS="gpn_p4096 gpn_p32768".
# usage: WORKERS=8 bash scripts/run_section41.sh        (set PY to choose the Python interpreter)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}; WORKERS=${WORKERS:-1}; REPS=${REPS:-128}; PREFIX=${PREFIX:-rerun_}
GPN_ARMS=${GPN_ARMS:-"gpn_p4096 gpn_p32768 gpn_p262144"}
H=../results/u14_comparison
cd "$ROOT/experiments"
for M in m5 m6; do
  if [ $M = m5 ]; then FAMS="TA3 TB"; else FAMS="TA5 TC"; fi
  HYP=""; for F in $FAMS; do HYP="$HYP $F=$H/single_fixed_hypers_$F.json"; done
  $PY u14_compare.py --families $FAMS --arms single_fixed single_mle random --replicates $REPS --workers $WORKERS \
      --gpus-per-worker 1 --total-observations 20 --run-name ${PREFIX}${M}_cpu_arms --fixed-hypers-json $HYP
  for A in $GPN_ARMS; do
    if [ $A = gpn_p262144 ]; then W=$(( (WORKERS + 1) / 2 )); G=2; else W=$WORKERS; G=1; fi
    $PY u14_compare.py --families $FAMS --arms $A --replicates $REPS --workers $W --gpus-per-worker $G \
        --total-observations 20 --run-name ${PREFIX}${M}_$A
  done
  # pool the arms as the aggregator expects, then aggregate
  C=$H/${PREFIX}${M}_combined
  for F in $FAMS; do
    mkdir -p $C/$F
    for A in single_fixed single_mle random; do ln -sfn ../../${PREFIX}${M}_cpu_arms/$F/$A $C/$F/$A; done
    for A in $GPN_ARMS; do ln -sfn ../../${PREFIX}${M}_$A/$F/$A $C/$F/$A; done
  done
  $PY u14_aggregate.py --run-dir $C --output-dir $C/aggregate
done
