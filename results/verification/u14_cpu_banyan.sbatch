#!/bin/bash
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --job-name=verify_u14cpu
#SBATCH --output=/home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/slurm_logs/%x_%j.out
set -uo pipefail
PY=/home/yusuke.ozaki/program/cx_bayes/ucb/.venv/bin/python
cd /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u14_cur/experiments
COMMON="--total-observations 20 --grid-source-json /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u10_gpn_ucb_initial_design/u10_gpn_ucb_initial_design.json --ess-fraction 0.65 --pcn-steps 48 --pcn-beta 0.3 --noise-std 0.1 --kernel-jitter 1e-08"
H=/home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u14_comparison
echo "== cpu arms $(date)"
$PY u14_compare.py $COMMON --families TA3 TB TA5 TC --arms single_fixed single_mle random --replicates 2 --workers 1 --gpus-per-worker 1 --run-name v_cpu_arms --fixed-hypers-json TA3=$H/single_fixed_hypers_TA3.json TB=$H/single_fixed_hypers_TB.json TA5=$H/single_fixed_hypers_TA5.json TC=$H/single_fixed_hypers_TC.json
for F in TA3 TB; do for A in single_fixed single_mle random; do $PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py $H/m5_cpu_arms/$F/$A /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u14_cur/results/u14_comparison/v_cpu_arms/$F/$A; done; done
for F in TA5 TC; do for A in single_fixed single_mle random; do $PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py $H/m6_cpu_arms/$F/$A /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u14_cur/results/u14_comparison/v_cpu_arms/$F/$A; done; done
echo "== done $(date)"
