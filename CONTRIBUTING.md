# Contributing

Thank you for your interest in this work.

## Reporting a problem or asking a question

Open a [GitHub issue](https://github.com/ozatamago/protocol-bo-ai4dd2026/issues) and include:

- what you ran (the command, and `git rev-parse HEAD`);
- your environment (OS, Python version, `pip freeze`, GPU model and driver if you ran GPU arms);
- the output, or the output of `scripts/check_rerun.py` if a re-run differs from the published records.

Reports of re-runs on other hardware (with the result of `scripts/check_rerun.py`) are welcome.

## Changing the code

`experiments/` is kept as it produced the paper's results (see `experiments/PROVENANCE.md`). Changes to it are
accepted only as fixes that keep the published results reproducible. Before opening a pull request, run

```bash
pytest
```

which regenerates every number of the paper from the run records and re-runs the CPU arms against them; GitHub
Actions runs the same tests on every pull request. Changes to `analysis/`, `scripts/` and the documentation are
welcome.
