#!/bin/bash
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --job-name=verify_u15Bb
#SBATCH --output=/home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/slurm_logs/%x_%j.out
set -uo pipefail
PY=/home/yusuke.ozaki/program/cx_bayes/ucb/.venv/bin/python
cd /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u15_candA/experiments
COMMON="--families PB-W16 PB-WIND16 --workers 1 --gpus-per-worker 1 --total-observations 40 --particles 16384 --grid-source-json /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u10_gpn_ucb_initial_design/u10_gpn_ucb_initial_design.json --ess-fraction 0.65 --pcn-steps 48 --pcn-beta 0.3 --pcn-mode segment-blocked --noise-std 0.1 --kernel-jitter 1e-08"
echo "== shared_gpn PB-WIND16 rep0 + PB-W16 rep1 $(date)"
$PY u15_compare.py $COMMON --families PB-WIND16 --arms shared_gpn --replicates 1 --run-name v_shared_gpn_wind_b
$PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u15_comparison/m10e_shared_gpn/PB-WIND16/shared_gpn /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u15_candA/results/u15_comparison/v_shared_gpn_wind_b/PB-WIND16/shared_gpn
$PY u15_compare.py $COMMON --families PB-W16 --arms shared_gpn --replicates 1 --replicate-start 1 --run-name v_shared_gpn_r1_b
$PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u15_comparison/m10e_shared_gpn/PB-W16/shared_gpn /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u15_candA/results/u15_comparison/v_shared_gpn_r1_b/PB-W16/shared_gpn
echo "== done $(date)"

