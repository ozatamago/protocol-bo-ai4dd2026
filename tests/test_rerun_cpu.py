"""Re-run one replicate of each CPU arm and check that it equals the published run record bit for bit."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
ENV = {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg"}

CASES = {
    # experiment, script, family, arms, published run, extra arguments
    "section41_TA3": ("u14_comparison", "u14_compare.py", "TA3", ["single_fixed", "single_mle", "random"], "m5_cpu_arms",
                      ["--total-observations", "20",
                       "--fixed-hypers-json", "TA3=../results/u14_comparison/single_fixed_hypers_TA3.json"]),
    "section42_PB-W16": ("u15_comparison", "u15_compare.py", "PB-W16", ["indep_single", "random"], "m10e_cpu_arms",
                         ["--total-observations", "40", "--particles", "16384", "--pcn-mode", "segment-blocked",
                          "--pcn-steps", "48",
                          "--fixed-hypers-json", "PB-W16=../results/u15_comparison/single_fixed_hypers_PB-W16.json"]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_cpu_arms_reproduce_published_records(case):
    experiment, script, family, arms, published, extra = CASES[case]
    run_name = f"tutorial_pytest_{case}"
    out = ROOT / "results" / experiment / run_name
    shutil.rmtree(out, ignore_errors=True)
    try:
        r = subprocess.run([sys.executable, script, "--families", family, "--arms", *arms, "--replicates", "1",
                            "--workers", "1", "--gpus-per-worker", "1", "--run-name", run_name, *extra],
                           cwd=EXP, env=ENV, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        for arm in arms:
            c = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_rerun.py"),
                                str(ROOT / "results" / experiment / published / family / arm), str(out / family / arm)],
                               capture_output=True, text=True)
            assert "ALL_MATCH" in c.stdout, c.stdout
    finally:
        shutil.rmtree(out, ignore_errors=True)
