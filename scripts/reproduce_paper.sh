#!/usr/bin/env bash
# Regenerate the aggregates, Figure 2, the executed-query figure of the appendix, and every experimental
# number of the paper from the published run records, and compare them with the paper.
# CPU only; about 3 minutes. Outputs: outputs/aggregate, outputs/figures, and the printed log.
# usage: bash scripts/reproduce_paper.sh            (set PY to choose the Python interpreter)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
cd "$ROOT/experiments"

echo "== Section 4.1 (composition): aggregates of the M5 and M6 runs"
for m in m5 m6; do
  $PY u14_aggregate.py --run-dir ../results/u14_comparison/${m}_combined --output-dir ../outputs/aggregate/$m > /dev/null
done
echo "== Section 4.2 (transfer across protocols): aggregate of the M10e runs"
$PY u15_compare_aggregate.py --run-dir ../results/u15_comparison/m10e_combined --output-dir ../outputs/aggregate/m10e > /dev/null

cd "$ROOT"
echo "== Figure 2 and the executed-query figure (fig:m10-execution-regret)"
$PY analysis/plot_experimental_summary.py > /dev/null
echo "== Comparison of the regenerated files with the published ones"
$PY scripts/compare_outputs.py
echo "== Every experimental number of the paper"
$PY analysis/paper_numbers.py
echo "figures: $(ls outputs/figures/*.pdf | xargs -n1 basename | tr '\n' ' ')"
