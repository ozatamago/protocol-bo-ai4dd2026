#!/bin/bash
# M10-E: extend the 16-protocol comparison to n=40, M=128.
# Fully self-contained and detached: determinism check -> CPU arms -> indep_gpn
# -> n=40 calibration check (auto-gated) -> shared_gpn -> pool + aggregate.
set -u
ROOT=/home/ozatamago/program/cx_bayes/ucb/noisy_ucb_experiments
PY=/home/ozatamago/program/cx_bayes/ucb/.venv/bin/python
EXP=$ROOT/experiments; RES=$ROOT/results/u15_comparison; RESB=$ROOT/results/u15_protocol_bandits
LOG=$RES/m10e_run.log; STATUS=$RES/m10e_STATUS.txt
HY="--fixed-hypers-json PB-W16=$RES/single_fixed_hypers_PB-W16.json PB-WIND16=$RES/single_fixed_hypers_PB-WIND16.json"
COMMON="--total-observations 40 --pcn-mode segment-blocked --pcn-steps 48 --particles 16384"
say(){ echo "[$(date '+%F %H:%M:%S')] $*" >> "$LOG"; }
st(){ echo "$1 ($(date '+%F %H:%M:%S'))" > "$STATUS"; }
cd "$EXP" || exit 1
st "STEP1 determinism check"; say "=== STEP 1: determinism check (2 reps, n=40) ==="
$PY u15_compare.py --families PB-W16 --arms shared_gpn --replicates 2 --workers 2 --gpus-per-worker 1 \
    $COMMON --run-name m10e_determinism >> "$LOG" 2>&1
$PY - >> "$LOG" 2>&1 <<'PYEOF'
import numpy as np, glob, sys
new=sorted(glob.glob('../results/u15_comparison/m10e_determinism/PB-W16/shared_gpn/rep_*.npz'))
ok=True
for f in new:
    r=f.split('rep_')[1][:4]
    old=f'../results/u15_comparison/m10_shared_gpn/PB-W16/shared_gpn/rep_{r}.npz'
    a=np.load(f); b=np.load(old)
    k=int(np.where(np.asarray(a['rounds'])==24)[0][0])+1
    for key in ('truth','simple_regret','per_protocol_regret','observed_flat'):
        x=np.asarray(a[key]); y=np.asarray(b[key])
        if key=='observed_flat': x=x[:24]; y=y[:24]
        elif x.ndim>=1 and x.shape[0]>len(y): x=x[:k]
        same=np.array_equal(x,y)
        print(f"DETERMINISM rep{r} {key}: {'MATCH' if same else 'MISMATCH'}")
        ok&=same
print("DETERMINISM_RESULT", "PASS" if ok else "FAIL")
PYEOF
if ! grep -q "DETERMINISM_RESULT PASS" "$LOG"; then st "STOPPED: determinism check failed"; say "ABORT: determinism mismatch"; exit 1; fi
say "determinism PASS"
st "STEP2 CPU arms"; say "=== STEP 2: CPU arms (M=128) ==="
$PY u15_compare.py --families PB-W16 PB-WIND16 --arms indep_single random --replicates 128 --workers 8 \
    --total-observations 40 $HY --run-name m10e_cpu_arms >> "$LOG" 2>&1
say "CPU arms done: $(find $RES/m10e_cpu_arms -name 'rep_*.npz'|wc -l)/512"
st "STEP3 indep_gpn"; say "=== STEP 3: indep_gpn (M=128, 8 GPUs) ==="
$PY u15_compare.py --families PB-W16 PB-WIND16 --arms indep_gpn --replicates 128 --workers 8 --gpus-per-worker 1 \
    $COMMON --run-name m10e_indep_gpn >> "$LOG" 2>&1
say "indep_gpn done: $(find $RES/m10e_indep_gpn -name 'rep_*.npz'|wc -l)/256"
st "STEP4 n=40 calibration check"; say "=== STEP 4: PB-W16 calibration at n=40 (M=32) ==="
$PY u15_protocol_bandits.py --families PB-W16 --replicates 32 --particles 16384 --workers 8 \
    --gpus-per-worker 1 --total-observations 40 --pcn-mode segment-blocked --run-name m10e_cal_n40 >> "$LOG" 2>&1
$PY u15_aggregate.py --run-dirs "$RESB/m10e_cal_n40" --output-dir "$RESB/m10e_cal_n40/aggregate" >> "$LOG" 2>&1
$PY - >> "$LOG" 2>&1 <<'PYEOF'
import csv, glob, numpy as np
rows=list(csv.DictReader(open(glob.glob('../results/u15_protocol_bandits/m10e_cal_n40/aggregate/coverage_by_cell.csv')[0])))
rej=sum(1 for r in rows if r.get('bh_reject','').lower() in ('true','1'))
acc=[]
for f in glob.glob('../results/u15_protocol_bandits/m10e_cal_n40/PB-W16/rep_*.npz'):
    with np.load(f) as z: acc.append(np.nanmedian(np.asarray(z['pcn_acceptance'],float)))
med=float(np.nanmedian(acc)); frac=rej/max(len(rows),1)
print(f"CAL_N40 cells={len(rows)} bh_rejected={rej} frac={frac:.5f} acceptance_median={med:.3f}")
print("CAL_N40_RESULT", "PASS" if frac<0.005 and 0.10<=med<=0.60 else "FAIL")
PYEOF
if ! grep -q "CAL_N40_RESULT PASS" "$LOG"; then st "STOPPED: n=40 calibration check failed (see log)"; say "ABORT: calibration"; exit 1; fi
say "calibration PASS"
st "STEP5 shared_gpn (~12 h)"; say "=== STEP 5: shared_gpn (M=128, 8 GPUs) ==="
$PY u15_compare.py --families PB-W16 PB-WIND16 --arms shared_gpn --replicates 128 --workers 8 --gpus-per-worker 1 \
    $COMMON --run-name m10e_shared_gpn >> "$LOG" 2>&1
say "shared_gpn done: $(find $RES/m10e_shared_gpn -name 'rep_*.npz'|wc -l)/256"
st "STEP6 aggregate"; say "=== STEP 6: pool + aggregate ==="
COMB=$RES/m10e_combined
for f in PB-W16 PB-WIND16; do mkdir -p "$COMB/$f"
  ln -sfn "$RES/m10e_shared_gpn/$f/shared_gpn" "$COMB/$f/shared_gpn"
  ln -sfn "$RES/m10e_indep_gpn/$f/indep_gpn"   "$COMB/$f/indep_gpn"
  ln -sfn "$RES/m10e_cpu_arms/$f/indep_single" "$COMB/$f/indep_single"
  ln -sfn "$RES/m10e_cpu_arms/$f/random"       "$COMB/$f/random"
done
$PY u15_compare_aggregate.py --run-dir "$COMB" --output-dir "$COMB/aggregate" >> "$LOG" 2>&1
A=$?
for f in PB-W16 PB-WIND16; do for a in shared_gpn indep_gpn indep_single random; do
  say "count $f/$a = $(ls $COMB/$f/$a/rep_*.npz 2>/dev/null|wc -l)"; done; done
[ "$A" -eq 0 ] && st "DONE OK  aggregate: $COMB/aggregate" || st "DONE WITH ISSUES agg_exit=$A see $LOG"
say "finished"
