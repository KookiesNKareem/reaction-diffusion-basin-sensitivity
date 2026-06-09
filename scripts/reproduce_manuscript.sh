#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/physics-paper-mpl}"

python3 scripts/make_analysis_figures.py
(
  cd paper
  tectonic main.tex
  tectonic supplemental.tex
)
