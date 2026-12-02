#!/bin/bash
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=verify_u15A
#SBATCH --output=/home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/slurm_logs/%x_%j.out
set -uo pipefail
PY=/home/yusuke.ozaki/program/cx_bayes/ucb/.venv/bin/python
cd /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u15_candA/experiments
COMMON="--families PB-W16 PB-WIND16 --workers 1 --gpus-per-worker 1 --total-observations 40 --particles 16384 --grid-source-json /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u10_gpn_ucb_initial_design/u10_gpn_ucb_initial_design.json --ess-fraction 0.65 --pcn-steps 48 --pcn-beta 0.3 --pcn-mode segment-blocked --noise-std 0.1 --kernel-jitter 1e-08"
echo "== cpu arms $(date)"
$PY u15_compare.py $COMMON --arms indep_single random --replicates 2 --run-name v_cpu_arms --fixed-hypers-json PB-W16=/home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u15_comparison/single_fixed_hypers_PB-W16.json PB-WIND16=/home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u15_comparison/single_fixed_hypers_PB-WIND16.json
for F in PB-W16 PB-WIND16; do for A in indep_single random; do $PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u15_comparison/m10e_cpu_arms/$F/$A /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u15_candA/results/u15_comparison/v_cpu_arms/$F/$A; done; done
echo "== indep_gpn $(date)"
$PY u15_compare.py $COMMON --arms indep_gpn --replicates 1 --run-name v_indep_gpn
for F in PB-W16 PB-WIND16; do $PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u15_comparison/m10e_indep_gpn/$F/indep_gpn /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u15_candA/results/u15_comparison/v_indep_gpn/$F/indep_gpn; done
echo "== shared_gpn $(date)"
$PY u15_compare.py $COMMON --families PB-W16 --arms shared_gpn --replicates 1 --run-name v_shared_gpn
$PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u15_comparison/m10e_shared_gpn/PB-W16/shared_gpn /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u15_candA/results/u15_comparison/v_shared_gpn/PB-W16/shared_gpn
echo "== done $(date)"
