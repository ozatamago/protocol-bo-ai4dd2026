#!/bin/bash
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --job-name=verify_u14gpn_small1
#SBATCH --output=/home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/slurm_logs/%x_%j.out
set -uo pipefail
PY=/home/yusuke.ozaki/program/cx_bayes/ucb/.venv/bin/python
export RUN_SUFFIX=banyan
cd /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u14_cur/experiments
COMMON="--total-observations 20 --grid-source-json /home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u10_gpn_ucb_initial_design/u10_gpn_ucb_initial_design.json --ess-fraction 0.65 --pcn-steps 48 --pcn-beta 0.3 --noise-std 0.1 --kernel-jitter 1e-08"
H=/home/yusuke.ozaki/program/cx_bayes/ucb/noisy_ucb_experiments/results/u14_comparison
echo "== gpn_p4096 $(date)"
$PY u14_compare.py $COMMON --families TA3 TB TA5 TC --arms gpn_p4096 --replicates 1 --workers 1 --gpus-per-worker 1 --run-name v_gpn_small1
for F in TA3 TB; do $PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py $H/m5_gpn_p4096/$F/gpn_p4096 /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u14_cur/results/u14_comparison/v_gpn_small1/$F/gpn_p4096; done
for F in TA5 TC; do $PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py $H/m6_gpn_p4096/$F/gpn_p4096 /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u14_cur/results/u14_comparison/v_gpn_small1/$F/gpn_p4096; done
echo "== gpn_p32768 $(date)"
$PY u14_compare.py $COMMON --families TA3 TB TA5 TC --arms gpn_p32768 --replicates 1 --workers 1 --gpus-per-worker 1 --run-name v_gpn_small1
for F in TA3 TB; do $PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py $H/m5_gpn_p32768/$F/gpn_p32768 /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u14_cur/results/u14_comparison/v_gpn_small1/$F/gpn_p32768; done
for F in TA5 TC; do $PY /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/tools/compare_npz.py $H/m6_gpn_p32768/$F/gpn_p32768 /home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/u14_cur/results/u14_comparison/v_gpn_small1/$F/gpn_p32768; done
echo "== done $(date)"
