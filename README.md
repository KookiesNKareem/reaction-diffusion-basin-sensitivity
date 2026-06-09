# Numerical Basin Sensitivity in Reaction-Diffusion Pattern Maps

This repository contains simulation code, analysis scripts, lightweight result summaries, and manuscript sources for a study of numerical robustness in reaction-diffusion pattern maps.

The project compares several spatial diffusion operators in two-dimensional reaction-diffusion systems while keeping the reaction update and time integration fixed. The main model is Gray-Scott, with a Brusselator sweep used as a control calculation.

## Repository Layout

- `src/rdrobust/`: Python package with reaction-diffusion solvers, metrics, and plotting helpers.
- `scripts/`: command-line scripts for running sweeps, basin statistics, sensitivity studies, and manuscript figure generation.
- `runs/`: CSV summaries used by the analysis and figure-generation scripts.
- `paper/`: manuscript source, supplemental material source, bibliography, cover letter, and data manifest.
- `tests/`: unit tests for core numerical behavior.

## Setup

Create an environment with Python 3.10 or newer, then install the package locally:

```bash
python3 -m pip install -e ".[dev]"
```

The main Python dependencies are `numpy`, `scipy`, `pandas`, and `matplotlib`. Building the manuscript also requires `tectonic`.

## Reproduce Figures And Manuscript

Regenerate the manuscript figures and compile both PDFs:

```bash
bash scripts/reproduce_manuscript.sh
```

The script runs `scripts/make_analysis_figures.py`, then compiles:

```bash
paper/main.tex
paper/supplemental.tex
```

## Run Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest tests
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` prevents unrelated globally installed pytest plugins from affecting the local test run.

## Main Scripts

- `scripts/run_sweep.py`: run Gray-Scott parameter sweeps.
- `scripts/run_basin_statistics.py`: run repeated-seed basin statistics.
- `scripts/run_boundary_scan.py`: run local boundary scans around selected parameter points.
- `scripts/run_refinement_study.py`: run fixed-domain refinement studies.
- `scripts/run_timestep_study.py`: run time-step sensitivity studies.
- `scripts/run_filter_sensitivity.py`: run initial-condition filtering tests.
- `scripts/run_brusselator_sweep.py`: run Brusselator control sweeps.
- `scripts/make_analysis_figures.py`: generate manuscript figures from result summaries.
