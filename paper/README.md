# paper/: LaTeX source of the camera-ready paper

- `main.tex`: manuscript (NeurIPS 2026 style, `[dblblindworkshop, final]`)
- `sections/`, `appendices/`: main text and appendices
- `figures/`: Figure 1 (`dna_assembly_protocols.tex`), Figure 2 and the executed-query figure with the CSV data behind
  them (regenerated from the run records by `../analysis/plot_experimental_summary.py`)
- `references.bib`, `neurips_2026.sty` (official, unmodified), `official_template/` (untouched template files)
- `main_theory_compact.tex`, `main_theory_appendix.tex`: variants that place the theory section differently

Build with `make` (or `latexmk -pdf -outdir=build main.tex`); the PDF is written to `build/main.pdf`.
