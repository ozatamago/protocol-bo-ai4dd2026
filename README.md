# Bayesian Optimization of Protocols

Camera-ready LaTeX source of the paper accepted to the
AI for Drug Discovery (AI4DD) workshop at NeurIPS 2026 (OpenReview Submission #85).

Authors: Yusuke Ozaki, Kazunari Kaizu, Koichi Takahashi

## Layout

- `main.tex`: manuscript (NeurIPS 2026 style, `[dblblindworkshop, final]`)
- `sections/`: main-text sections
- `appendices/`: proofs, notation, and experiment details
- `figures/`: paper figures and the CSV data behind them
- `scripts/`: plotting scripts that generate the figures from the CSV files
- `references.bib`: bibliography
- `neurips_2026.sty`: official NeurIPS 2026 style file (unmodified)
- `official_template/`: untouched files from the official template bundle
- `main_theory_compact.tex`, `main_theory_appendix.tex`: variants that place the
  theory section differently

## Build

```sh
latexmk -pdf -outdir=build main.tex
```

The PDF is written to `build/main.pdf`.
