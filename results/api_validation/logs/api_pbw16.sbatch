#!/bin/bash
#SBATCH --partition=all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=api_pbw16
#SBATCH --output=/home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/slurm_logs/%x_%j.out
set -uo pipefail
cd /home/yusuke.ozaki/program/cx_bayes/ucb/protocol-bo-ai4dd2026
export XLA_PYTHON_CLIENT_PREALLOCATE=false
/home/yusuke.ozaki/program/cx_bayes/ucb/release_verify/apienv/bin/python -u validation/run_pbw16.py --reps $REPS
