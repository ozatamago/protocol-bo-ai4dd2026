"""Regression tests: the published run records still give the paper's aggregates, figures and numbers.

These run scripts/reproduce_paper.sh step by step (CPU only, about 30 seconds in total).
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "JAX_PLATFORMS": "cpu", "MPLBACKEND": "Agg"}


def run(args, cwd=ROOT):
    result = subprocess.run([sys.executable, *args], cwd=cwd, env=ENV, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


def test_aggregates_figures_and_paper_numbers():
    exp = ROOT / "experiments"
    for m in ("m5", "m6"):
        run(["u14_aggregate.py", "--run-dir", f"../results/u14_comparison/{m}_combined",
             "--output-dir", f"../outputs/aggregate/{m}"], cwd=exp)
    run(["u15_compare_aggregate.py", "--run-dir", "../results/u15_comparison/m10e_combined",
         "--output-dir", "../outputs/aggregate/m10e"], cwd=exp)
    run(["analysis/plot_experimental_summary.py"])
    assert "all regenerated files agree" in run(["scripts/compare_outputs.py"])
    assert "79/79 numbers agree with the paper" in run(["analysis/paper_numbers.py"])
